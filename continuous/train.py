"""Train and evaluate sentence-level (continuous) recognition on LIBRAS-EQT-UECE with CTC.

    python -m continuous.train                                   # all splits, GPU if available
    python -m continuous.train --splits official --epochs 60     # one split
    python -m continuous.train --batch-size 16                   # if the GPU runs out of memory

Writes results/continuous_uece.json (small, safe to share) and checkpoints under data/uece/runs/ (git-ignored).
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common.dataset import RESULTS
from continuous import ctc
from continuous.model import SentenceCTC
from continuous.uece import UECE, Corpus, build_corpus, split, xy_columns

SIGNER_SPLITS = [f"signer-{k}" for k in range(1, 6)]


# ----------------------------------------------------------------------------------------------- heat guard

def _cpu_temp() -> float | None:
    """Hottest CPU sensor in deg C (Linux coretemp / x86_pkg_temp); None elsewhere."""
    vals = []
    for d in glob.glob("/sys/class/hwmon/hwmon*"):
        try:
            if open(f"{d}/name").read().strip() in ("coretemp", "k10temp", "zenpower"):
                vals += [int(open(f).read()) / 1000 for f in glob.glob(f"{d}/temp*_input")]
        except OSError:
            pass
    if not vals:
        for d in glob.glob("/sys/class/thermal/thermal_zone*"):
            try:
                if "x86_pkg" in open(f"{d}/type").read():
                    vals.append(int(open(f"{d}/temp").read()) / 1000)
            except OSError:
                pass
    return max(vals) if vals else None


def _gpu_temp() -> float | None:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
        return float(out.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


class HeatGuard:
    """Pauses training while the CPU or GPU is above its limit, until both are well below it again."""

    def __init__(self, max_cpu: float, max_gpu: float, gpu: bool):
        self.max_cpu, self.max_gpu, self.gpu = max_cpu, max_gpu, gpu
        self.pauses, self.paused_s, self.peak_cpu, self.peak_gpu = 0, 0.0, None, None

    def _read(self):
        c, g = _cpu_temp(), (_gpu_temp() if self.gpu else None)
        if c is not None:
            self.peak_cpu = max(self.peak_cpu or c, c)
        if g is not None:
            self.peak_gpu = max(self.peak_gpu or g, g)
        return c, g

    def check(self):
        c, g = self._read()
        hot = (c is not None and c >= self.max_cpu) or (g is not None and g >= self.max_gpu)
        if not hot:
            return
        self.pauses += 1
        t0 = time.time()
        print(f"  [heat] CPU {c} C, GPU {g} C: pausing until CPU < {self.max_cpu - 10} and GPU < {self.max_gpu - 8}",
              flush=True)
        while True:
            time.sleep(20)
            c, g = self._read()
            if (c is None or c < self.max_cpu - 10) and (g is None or g < self.max_gpu - 8):
                break
        self.paused_s += time.time() - t0
        print(f"  [heat] resumed after {time.time() - t0:.0f} s (CPU {c} C, GPU {g} C)", flush=True)

    def summary(self):
        return {"pauses": self.pauses, "paused_seconds": round(self.paused_s), "peak_cpu_c": self.peak_cpu,
                "peak_gpu_c": self.peak_gpu, "limits_c": {"cpu": self.max_cpu, "gpu": self.max_gpu}}


# ----------------------------------------------------------------------------------------------- data

class Sequences(Dataset):
    def __init__(self, corpus: Corpus, idx: list[int], w2i: dict, augment: bool, xs, ys):
        self.x = [corpus.feats[i] for i in idx]
        self.y = [[w2i[w] for w in corpus.entries[i].words] for i in idx]
        self.idx, self.augment, self.xs, self.ys = idx, augment, xs, ys

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i], self.idx[i]


def augment_seq(x: np.ndarray, rng: np.random.Generator, xs, ys) -> np.ndarray:
    """Speed change (0.8-1.25x, nearest frame), small rotation / scale / shift of the xy points, and jitter."""
    T = len(x)
    n = max(8, int(round(T / rng.uniform(0.8, 1.25))))
    x = x[np.round(np.linspace(0, T - 1, n)).astype(int)].copy()
    px, py = x[:, xs], x[:, ys]
    present = (px != 0) | (py != 0)
    a, s = np.deg2rad(rng.normal(0, 8)), rng.uniform(0.9, 1.1)
    sx, sy = rng.normal(0, 0.05, 2)
    nx = s * (np.cos(a) * px - np.sin(a) * py) + sx + rng.normal(0, 0.01, px.shape)
    ny = s * (np.sin(a) * px + np.cos(a) * py) + sy + rng.normal(0, 0.01, py.shape)
    x[:, xs], x[:, ys] = np.where(present, nx, 0), np.where(present, ny, 0)
    return x


def with_deltas(x: np.ndarray) -> np.ndarray:
    d = np.zeros_like(x)
    d[1:] = np.clip(x[1:] - x[:-1], -1, 1)
    return np.concatenate([x, d], axis=1)


def make_collate(augment: bool, xs, ys):
    def collate(batch):
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,))))
        xs_ = [with_deltas(augment_seq(x, rng, xs, ys) if augment else x) for x, _, _ in batch]
        lengths = torch.tensor([len(x) for x in xs_])
        X = torch.zeros(len(batch), int(lengths.max()), xs_[0].shape[1])
        for i, x in enumerate(xs_):
            X[i, :len(x)] = torch.from_numpy(x)
        targets = torch.tensor([t for _, y, _ in batch for t in y], dtype=torch.long)
        tl = torch.tensor([len(y) for _, y, _ in batch])
        return X, lengths, targets, tl, [i for _, _, i in batch]
    return collate


# ----------------------------------------------------------------------------------------------- train / eval

@torch.no_grad()
def infer(model, loader, device, amp):
    """Per-utterance (T', V) log-probabilities as float32 CPU tensors, in loader order, with corpus indices."""
    model.eval()
    out, ids = [], []
    for X, L, _, _, idx in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits, ol = model(X.to(device, non_blocking=True), L)
        lp = logits.float().log_softmax(-1).cpu()
        out += [lp[b, :ol[b]] for b in range(len(idx))]
        ids += idx
    return out, ids


def evaluate(model, loader, corpus, i2w, device, amp, beam_width=0, phrases=None):
    lps, ids = infer(model, loader, device, amp)
    refs = [list(corpus.entries[i].words) for i in ids]
    greedy = [[i2w[t] for t in ctc.greedy(lp.numpy())] for lp in lps]
    res = {"wer_greedy": ctc.wer(refs, greedy),
           "sentence_error_greedy": float(np.mean([r != h for r, h in zip(refs, greedy)]))}
    multi = [k for k, r in enumerate(refs) if len(r) > 1]
    single = [k for k, r in enumerate(refs) if len(r) == 1]
    if multi:
        res["wer_greedy_multiword"] = ctc.wer([refs[k] for k in multi], [greedy[k] for k in multi])
    if single:
        res["single_sign_acc_greedy"] = float(np.mean([refs[k] == greedy[k] for k in single]))
    if beam_width:
        bm = [[i2w[t] for t in ctc.beam(lp.numpy(), beam_width)] for lp in lps]
        res["wer_beam"] = ctc.wer(refs, bm)
    if phrases:
        words = [[i2w[t] for t in p] for p in phrases]
        pick = [words[ctc.phrase_list(lp.to(device), phrases)] for lp in lps]
        res["phrase_list_acc"] = float(np.mean([r == p for r, p in zip(refs, pick)]))
        res["phrase_list_wer"] = ctc.wer(refs, pick)
    res["examples"] = [{"ref": " ".join(r), "greedy": " ".join(h)}
                       for r, h in list(zip(refs, greedy))[:: max(1, len(refs) // 15)][:15]]
    res["n"] = len(refs)
    return res


def run_split(name: str, corpus: Corpus, args, device, guard: HeatGuard) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    parts = split(corpus, name, seed=args.seed)
    vocab = corpus.vocab
    w2i = {w: i + 1 for i, w in enumerate(vocab)}
    i2w = {i: w for w, i in w2i.items()}
    xs, ys = xy_columns(corpus.feats[0].shape[1], face=not args.no_face)
    dsets = {p: Sequences(corpus, parts[p], w2i, p == "train", xs, ys) for p in parts}
    pin = device.type == "cuda"
    mk = lambda p, shuffle, bs: DataLoader(dsets[p], batch_size=bs, shuffle=shuffle, num_workers=args.workers,
                                           collate_fn=make_collate(p == "train", xs, ys), pin_memory=pin,
                                           drop_last=shuffle and len(dsets[p]) > bs)
    train_dl = mk("train", True, args.batch_size)
    dev_dl, test_dl = mk("dev", False, 2 * args.batch_size), mk("test", False, 2 * args.batch_size)

    in_dim = 2 * corpus.feats[0].shape[1]
    model = SentenceCTC(in_dim, len(vocab), d=args.dim, hidden=args.hidden, layers=args.layers).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    print(f"\n=== {name}: train {len(dsets['train'])}, dev {len(dsets['dev'])}, test {len(dsets['test'])}, "
          f"{len(vocab)} words, {n_params / 1e6:.2f} M params, {device}{' + AMP' if amp else ''}", flush=True)

    best, best_state, best_epoch, bad, step = math.inf, None, 0, 0, 0
    t0 = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for X, L, tg, tl, _ in train_dl:
            X = X.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits, ol = model(X, L)
            lp = logits.float().log_softmax(-1).transpose(0, 1)            # CTC in float32
            loss = F.ctc_loss(lp, tg.to(device), ol, tl, blank=ctc.BLANK, zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, nb, step = tot + loss.item(), nb + 1, step + 1
            if step % 25 == 0:
                guard.check()
        if epoch % args.eval_every == 0 or epoch == args.epochs:
            dev = evaluate(model, dev_dl, corpus, i2w, device, amp)
            history.append({"epoch": epoch, "loss": tot / max(nb, 1), "dev_wer": dev["wer_greedy"]})
            mark = ""
            if dev["wer_greedy"] < best:
                best, best_epoch, bad, mark = dev["wer_greedy"], epoch, 0, " *"
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            else:
                bad += args.eval_every
            print(f"  epoch {epoch:3d}  loss {tot / max(nb, 1):.3f}  dev WER {dev['wer_greedy']:.1%}"
                  f"  ({time.time() - t0:.0f} s){mark}", flush=True)
            if bad >= args.patience:
                print(f"  no dev improvement for {args.patience} epochs; stopping", flush=True)
                break
    train_s = time.time() - t0
    model.load_state_dict(best_state)
    phrases = sorted({tuple(w2i[w] for w in e.words) for e in corpus.entries})
    t1 = time.time()
    test = evaluate(model, test_dl, corpus, i2w, device, amp, beam_width=args.beam, phrases=[list(p) for p in phrases])
    print(f"  TEST {name}: WER greedy {test['wer_greedy']:.1%}, beam {test.get('wer_beam', float('nan')):.1%}, "
          f"sentence error {test['sentence_error_greedy']:.1%}, phrase-list acc {test['phrase_list_acc']:.1%}",
          flush=True)
    runs = args.root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "vocab": vocab, "args": vars(args) | {"root": str(args.root)},
                "in_dim": in_dim}, runs / f"{name}.pt")
    res = {"n_train": len(dsets["train"]), "n_dev": len(dsets["dev"]), "n_test": len(dsets["test"]),
           "vocab": len(vocab), "params": n_params, "best_epoch": best_epoch, "dev_wer_greedy": best,
           "train_seconds": round(train_s), "eval_seconds": round(time.time() - t1), "test": test,
           "history": history}
    if device.type == "cuda":
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    return res


def env_info(device):
    info = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
            "device": str(device)}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=UECE, help="folder with Landmarks.zip (or extracted) + annotations")
    ap.add_argument("--splits", default="official,unseen,signer",
                    help="comma list: official, unseen, signer (= signer-1..5), signer-<k>")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=192)
    ap.add_argument("--hidden", type=int, default=192)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=5)
    ap.add_argument("--patience", type=int, default=30, help="epochs without dev improvement before stopping")
    ap.add_argument("--beam", type=int, default=10, help="beam width for the test set (0 = greedy only)")
    ap.add_argument("--no-face", action="store_true", help="hands and pose only")
    ap.add_argument("--device", default="auto", help="auto, cuda or cpu")
    ap.add_argument("--no-amp", action="store_true", help="disable mixed precision on the GPU")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads for PyTorch (fewer = cooler)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes (0 = main process)")
    ap.add_argument("--max-cpu-temp", type=float, default=90.0)
    ap.add_argument("--max-gpu-temp", type=float, default=83.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fetch", action="store_true", help="do not download the annotation files")
    ap.add_argument("--out", type=Path, default=RESULTS / "continuous_uece.json")
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    names = []
    for s in args.splits.split(","):
        names += SIGNER_SPLITS if s.strip() == "signer" else [s.strip()]

    t = time.time()
    corpus = build_corpus(args.root, face=not args.no_face, fetch=not args.no_fetch)
    print(f"corpus: {len(corpus.entries)} recordings, {len(corpus.vocab)} words, feature dim "
          f"{corpus.feats[0].shape[1]} (+ deltas), loaded in {time.time() - t:.0f} s", flush=True)

    guard = HeatGuard(args.max_cpu_temp, args.max_gpu_temp, device.type == "cuda")
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    results.update({"dataset": "LIBRAS-EQT-UECE (Zenodo 21398895, CC BY-NC 4.0), landmarks",
                    "targets": "Portuguese words from label_char (the release has no Libras glosses)",
                    "n_recordings": len(corpus.entries), "missing_landmarks": corpus.missing,
                    "hand_only_recordings": corpus.source.count("hand"), "env": env_info(device),
                    "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}})
    results.setdefault("splits", {})
    for name in names:
        results["splits"][name] = run_split(name, corpus, args, device, guard)
        done = [s for s in SIGNER_SPLITS if s in results["splits"]]
        if done:
            ws = [results["splits"][s]["test"]["wer_greedy"] for s in done]
            results["signer_independent"] = {"folds": done, "wer_greedy_mean": float(np.mean(ws)),
                                             "wer_greedy_std": float(np.std(ws))}
        results["heat"] = guard.summary()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {args.out}; heat: {guard.summary()}")
    print("\nsummary (test WER, greedy):")
    for n, r in results["splits"].items():
        print(f"  {n:10s} {r['test']['wer_greedy']:6.1%}   phrase-list acc {r['test']['phrase_list_acc']:.1%}")
    return results


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
