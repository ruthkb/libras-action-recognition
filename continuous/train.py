"""Train and evaluate sentence-level (continuous) recognition on LIBRAS-EQT-UECE with CTC.

    python -m continuous.train                                   # all splits, GPU if available
    python -m continuous.train --splits official --epochs 60     # one split
    python -m continuous.train --batch-size 16                   # if the GPU runs out of memory
    python -m continuous.train --tag concat --splits unseen3,official --concat-prob 0.5 --time-mask 0.5
    python -m continuous.train --tag gloss --target gloss --context conv

Without --tag: results/continuous_uece.json and data/uece/runs/<split>.pt (the first round's layout). With --tag:
results/continuous/<tag>.json and data/uece/runs/<tag>/<split>.pt. Every test prediction goes to a folder named like
the JSON (results/continuous/<tag>/<split>.predictions.jsonl, git-ignored). Checkpoints are git-ignored.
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
from continuous.gloss import GLOSS, intent_of, nearest, to_gloss
from continuous.model import CONTEXTS, SentenceCTC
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

def targets_for(corpus: Corpus, target: str) -> list[tuple]:
    """Target token sequence per corpus entry: the Portuguese words, or their pseudo-glosses (continuous/gloss.py)."""
    if target == "words":
        return [e.words for e in corpus.entries]
    if target == "gloss":
        return [to_gloss(e.words) for e in corpus.entries]
    raise ValueError(f"unknown target {target!r}")


class Sequences(Dataset):
    """Raw per-frame features and target ids. In training, with probability ``concat_prob`` a recording is followed by
    1 to ``concat_max - 1`` other random recordings, and their targets are joined: sequences that never occur in the
    data, so the model cannot rely on recognising a whole known sentence."""

    def __init__(self, corpus: Corpus, idx: list[int], w2i: dict, tgt: list[tuple], train: bool,
                 concat_prob: float = 0.0, concat_max: int = 3, seed: int = 0):
        self.x = [corpus.feats[i] for i in idx]
        self.y = [[w2i[w] for w in tgt[i]] for i in idx]
        self.idx, self.train = idx, train
        self.concat_prob, self.concat_max = concat_prob, concat_max
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x, y = self.x[i], self.y[i]
        if self.train and self.concat_prob > 0 and self.rng.random() < self.concat_prob:
            extra = self.rng.integers(0, len(self.x), int(self.rng.integers(1, self.concat_max)))
            x = np.concatenate([x] + [self.x[j] for j in extra])
            y = y + [t for j in extra for t in self.y[j]]
        return x, y, self.idx[i]


def collate(batch):
    """Pads raw features; augmentation and deltas are done on the device (see prepare_batch)."""
    lengths = torch.tensor([len(x) for x, _, _ in batch])
    X = torch.zeros(len(batch), int(lengths.max()), batch[0][0].shape[1])
    for i, (x, _, _) in enumerate(batch):
        X[i, :len(x)] = torch.from_numpy(x)
    targets = torch.tensor([t for _, y, _ in batch for t in y], dtype=torch.long)
    tl = torch.tensor([len(y) for _, y, _ in batch])
    return X, lengths, targets, tl, [i for _, _, i in batch]


def _time_mask(T: int, L: torch.Tensor, device) -> torch.Tensor:
    return torch.arange(T, device=device)[None, :] < L.to(device)[:, None]


@torch.no_grad()
def augment_batch(X: torch.Tensor, L: torch.Tensor, xs, ys, gen: torch.Generator, mask_prob: float = 0.0):
    """On the device, per recording: speed 0.8-1.25x (nearest frame), rotation ~N(0, 8 deg), scale 0.9-1.1,
    shift ~N(0, 0.05), jitter ~N(0, 0.01) on the present xy points; optionally zero 1-2 blocks of up to 10 % of the
    frames (time masking). X: (B, T, D) padded, L: (B,) lengths on the CPU. Returns new X and L."""
    dev, B = X.device, X.shape[0]
    rnd = lambda *s: torch.rand(*s, generator=gen, device=dev)
    nrm = lambda *s: torch.randn(*s, generator=gen, device=dev)
    Ld = L.to(dev).float()
    n = torch.clamp(torch.round(Ld / (0.8 + 0.45 * rnd(B))), min=8).long()
    Tn = int(n.max())
    t = torch.arange(Tn, device=dev)[None, :].float()
    pos = torch.round(t * (Ld[:, None] - 1) / torch.clamp(n[:, None].float() - 1, min=1))
    pos = torch.minimum(pos, Ld[:, None] - 1).long()
    X = torch.gather(X, 1, pos[:, :, None].expand(-1, -1, X.shape[2]))
    valid = _time_mask(Tn, n, dev)
    X = X * valid[:, :, None]
    xs_t, ys_t = torch.as_tensor(xs, device=dev), torch.as_tensor(ys, device=dev)
    px, py = X[:, :, xs_t], X[:, :, ys_t]
    present = (px != 0) | (py != 0)
    a = torch.deg2rad(8 * nrm(B))[:, None, None]
    s = (0.9 + 0.2 * rnd(B))[:, None, None]
    sh = 0.05 * nrm(B, 2)
    nx = s * (torch.cos(a) * px - torch.sin(a) * py) + sh[:, 0, None, None] + 0.01 * nrm(*px.shape)
    ny = s * (torch.sin(a) * px + torch.cos(a) * py) + sh[:, 1, None, None] + 0.01 * nrm(*py.shape)
    X[:, :, xs_t] = torch.where(present, nx, torch.zeros_like(nx))
    X[:, :, ys_t] = torch.where(present, ny, torch.zeros_like(ny))
    if mask_prob > 0:
        keep = torch.ones(B, Tn, dtype=torch.bool, device=dev)
        for _ in range(2):
            on = rnd(B) < mask_prob
            width = torch.floor(rnd(B) * torch.clamp(0.1 * n.float(), min=1)).long() + 1
            start = torch.floor(rnd(B) * torch.clamp(n - width, min=1).float()).long()
            blk = (t >= start[:, None]) & (t < (start + width)[:, None]) & on[:, None]
            keep &= ~blk
        X = X * keep[:, :, None]
    return X, n.cpu()


def add_deltas(X: torch.Tensor, L: torch.Tensor) -> torch.Tensor:
    """Appends frame-to-frame differences (clipped to +-1; zero on the first frame and on padding)."""
    d = torch.zeros_like(X)
    d[:, 1:] = torch.clamp(X[:, 1:] - X[:, :-1], -1, 1)
    d = d * _time_mask(X.shape[1], L, X.device)[:, :, None]
    return torch.cat([X, d], dim=2)


def prepare_batch(X, L, device, augment: bool = False, xs=None, ys=None, gen=None, mask_prob: float = 0.0):
    X = X.to(device, non_blocking=True)
    if augment:
        X, L = augment_batch(X, L, xs, ys, gen, mask_prob)
    return add_deltas(X, L), L


# ----------------------------------------------------------------------------------------------- train / eval

@torch.no_grad()
def infer(model, loader, device, amp):
    """Per-utterance (T', V) log-probabilities as float32 CPU tensors, in loader order, with corpus indices."""
    model.eval()
    out, ids = [], []
    for X, L, _, _, idx in loader:
        X, L = prepare_batch(X, L, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            logits, ol = model(X, L)
        lp = logits.float().log_softmax(-1).cpu()
        out += [lp[b, :ol[b]] for b in range(len(idx))]
        ids += idx
    return out, ids


def _content(seq):
    """Drops the words continuous/gloss.py marks as unsigned (articles, prepositions, copula)."""
    return [w for w in seq if GLOSS.get(w, w) != ""]


def evaluate(model, loader, corpus, tgt, i2w, device, amp, beam_width=0, labels=None, dump=False):
    """labels: the known labels as {target tuple: Portuguese words}, for phrase-list decoding, nearest-label
    matching and intents. dump=True also returns every prediction."""
    lps, ids = infer(model, loader, device, amp)
    refs = [list(tgt[i]) for i in ids]
    greedy = [[i2w[t] for t in ctc.greedy(lp.numpy())] for lp in lps]
    res = {"wer_greedy": ctc.wer(refs, greedy),
           "sentence_error_greedy": float(np.mean([r != h for r, h in zip(refs, greedy)]))}
    multi = [k for k, r in enumerate(refs) if len(corpus.entries[ids[k]].words) > 1]
    single = [k for k, r in enumerate(refs) if len(corpus.entries[ids[k]].words) == 1]
    if multi:
        res["wer_greedy_multiword"] = ctc.wer([refs[k] for k in multi], [greedy[k] for k in multi])
    if single:
        res["single_sign_acc_greedy"] = float(np.mean([refs[k] == greedy[k] for k in single]))
    if all(w in GLOSS for r in refs for w in r):          # Portuguese-word targets: also score content words only
        res["wer_content_greedy"] = ctc.wer([_content(r) for r in refs], [_content(h) for h in greedy])
    bm = None
    if beam_width:
        bm = [[i2w[t] for t in ctc.beam(lp.numpy(), beam_width)] for lp in lps]
        res["wer_beam"] = ctc.wer(refs, bm)
    pick = near = None
    if labels:
        w2i = {w: i for i, w in i2w.items()}
        keys = list(labels)
        phrases = [[w2i[w] for w in k] for k in keys]
        pick = [keys[ctc.phrase_list(lp.to(device), phrases)] for lp in lps]
        res["phrase_list_acc"] = float(np.mean([tuple(r) == p for r, p in zip(refs, pick)]))
        res["phrase_list_wer"] = ctc.wer(refs, [list(p) for p in pick])
        near = [keys[nearest(h, keys)] for h in greedy]
        res["nearest_label_acc_greedy"] = float(np.mean([tuple(r) == k for r, k in zip(refs, near)]))
        ref_int = [intent_of(corpus.entries[i].words) for i in ids]
        res["intent_acc_phrase_list"] = float(np.mean([intent_of(labels[p]) == r for p, r in zip(pick, ref_int)]))
        res["intent_acc_nearest_greedy"] = float(np.mean([intent_of(labels[k]) == r for k, r in zip(near, ref_int)]))
    res["examples"] = [{"ref": " ".join(r), "greedy": " ".join(h)}
                       for r, h in list(zip(refs, greedy))[:: max(1, len(refs) // 15)][:15]]
    res["n"] = len(refs)
    if not dump:
        return res
    preds = []
    for k, i in enumerate(ids):
        e = corpus.entries[i]
        p = {"fileid": e.fileid, "signer": e.signer, "label": " ".join(e.words), "intent": intent_of(e.words),
             "ref": " ".join(refs[k]), "greedy": " ".join(greedy[k])}
        if bm is not None:
            p["beam"] = " ".join(bm[k])
        if pick is not None:
            p["phrase_list"] = " ".join(pick[k])
            p["nearest_label"] = " ".join(labels[near[k]])
        preds.append(p)
    return res, preds


def paths_for(args, split_name: str):
    """Checkpoint and predictions paths. Predictions sit next to the results JSON, in a folder of the same name
    (results/continuous/<tag>/); checkpoints in data/uece/runs/<tag>/, or data/uece/runs/ without --tag (the first
    round's layout), so runs never overwrite each other."""
    runs = args.root / "runs" / args.tag if args.tag else args.root / "runs"
    return runs / f"{split_name}.pt", args.out.with_suffix("") / f"{split_name}.predictions.jsonl"


def run_split(name: str, corpus: Corpus, args, device, guard: HeatGuard) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(args.seed)
    parts = split(corpus, name, seed=args.seed)
    tgt = targets_for(corpus, args.target)
    vocab = sorted({w for t in tgt for w in t})
    w2i = {w: i + 1 for i, w in enumerate(vocab)}
    i2w = {i: w for w, i in w2i.items()}
    xs, ys = xy_columns(corpus.feats[0].shape[1], face=not args.no_face)
    dsets = {p: Sequences(corpus, parts[p], w2i, tgt, p == "train", args.concat_prob, args.concat_max, args.seed)
             for p in parts}
    pin = device.type == "cuda"
    mk = lambda p, shuffle, bs: DataLoader(dsets[p], batch_size=bs, shuffle=shuffle, num_workers=args.workers,
                                           collate_fn=collate, pin_memory=pin,
                                           drop_last=shuffle and len(dsets[p]) > bs)
    train_dl = mk("train", True, args.batch_size)
    dev_dl, test_dl = mk("dev", False, 2 * args.batch_size), mk("test", False, 2 * args.batch_size)

    in_dim = 2 * corpus.feats[0].shape[1]
    model = SentenceCTC(in_dim, len(vocab), d=args.dim, hidden=args.hidden, layers=args.layers,
                        context=args.context).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps = args.epochs * max(1, len(train_dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    amp = device.type == "cuda" and not args.no_amp
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"\n=== {args.tag or 'run'} / {name}: train {len(dsets['train'])}, dev {len(dsets['dev'])}, "
          f"test {len(dsets['test'])}, {len(vocab)} {args.target}, context {args.context}, "
          f"concat {args.concat_prob}, time mask {args.time_mask}, {n_params / 1e6:.2f} M params, "
          f"{device}{' + AMP' if amp else ''}", flush=True)

    best, best_state, best_epoch, bad, step = math.inf, None, 0, 0, 0
    t0 = time.time()
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for X, L, tg, tl, _ in train_dl:
            X, L = prepare_batch(X, L, device, True, xs, ys, gen, args.time_mask)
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
            dev = evaluate(model, dev_dl, corpus, tgt, i2w, device, amp)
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
    labels = {}
    for e, t in zip(corpus.entries, tgt):
        labels.setdefault(tuple(t), e.words)
    t1 = time.time()
    test, preds = evaluate(model, test_dl, corpus, tgt, i2w, device, amp, beam_width=args.beam, labels=labels,
                           dump=True)
    print(f"  TEST {name}: WER greedy {test['wer_greedy']:.1%}, beam {test.get('wer_beam', float('nan')):.1%}, "
          f"sentence error {test['sentence_error_greedy']:.1%}, phrase-list acc {test['phrase_list_acc']:.1%}, "
          f"intent acc {test['intent_acc_phrase_list']:.1%}", flush=True)
    ckpt, pred_path = paths_for(args, name)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best_state, "vocab": vocab, "args": vars(args) | {"root": str(args.root)},
                "in_dim": in_dim}, ckpt)
    write_predictions(pred_path, preds)
    res = {"n_train": len(dsets["train"]), "n_dev": len(dsets["dev"]), "n_test": len(dsets["test"]),
           "vocab": len(vocab), "params": n_params, "best_epoch": best_epoch, "dev_wer_greedy": best,
           "train_seconds": round(train_s), "eval_seconds": round(time.time() - t1), "test": test,
           "history": history}
    if device.type == "cuda":
        res["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    return res


def write_predictions(path: Path, preds: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def env_info(device):
    info = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
            "device": str(device)}
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
        info["vram_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1)
    return info


def expand_splits(spec: str) -> list[str]:
    """official, signer (= signer-1..5), signer-<k>, unseen, unseen-<k>, unseen<n> (= unseen-0..n-1)."""
    names = []
    for s in (x.strip() for x in spec.split(",")):
        if s == "signer":
            names += SIGNER_SPLITS
        elif s.startswith("unseen") and s[6:].isdigit():
            names += [f"unseen-{k}" for k in range(int(s[6:]))]
        elif s:
            names.append(s)
    return names


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=UECE, help="folder with Landmarks.zip (or extracted) + annotations")
    ap.add_argument("--splits", default="official,unseen,signer",
                    help="comma list: official, signer (= signer-1..5), signer-<k>, unseen, unseen-<k>, "
                         "unseen<n> (= unseen-0..n-1)")
    ap.add_argument("--tag", default="", help="experiment name: results/continuous/<tag>.json, checkpoints in "
                                              "data/uece/runs/<tag>/ (default: the first round's paths)")
    ap.add_argument("--target", default="words", choices=["words", "gloss"],
                    help="Portuguese words, or pseudo-glosses (continuous/gloss.py)")
    ap.add_argument("--context", default="bigru", choices=list(CONTEXTS),
                    help="bigru = whole utterance, gru = past only, conv = about 60 frames around each step")
    ap.add_argument("--concat-prob", type=float, default=0.0,
                    help="probability of joining a training recording with 1-2 others (new sequences)")
    ap.add_argument("--concat-max", type=int, default=3, help="most recordings joined into one")
    ap.add_argument("--time-mask", type=float, default=0.0,
                    help="probability (per block, 2 blocks) of blanking up to 10 %% of the frames")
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
    ap.add_argument("--threads", type=int, default=2, help="CPU threads for PyTorch (fewer = cooler)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader worker processes (0 = main process)")
    ap.add_argument("--max-cpu-temp", type=float, default=90.0)
    ap.add_argument("--max-gpu-temp", type=float, default=83.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-fetch", action="store_true", help="do not download the annotation files")
    ap.add_argument("--out", type=Path, default=None,
                    help="results JSON (default results/continuous/<tag>.json, or results/continuous_uece.json)")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.out is None:
        args.out = RESULTS / "continuous" / f"{args.tag}.json" if args.tag else RESULTS / "continuous_uece.json"

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    names = expand_splits(args.splits)

    t = time.time()
    corpus = build_corpus(args.root, face=not args.no_face, fetch=not args.no_fetch)
    print(f"corpus: {len(corpus.entries)} recordings, {len(corpus.vocab)} words, feature dim "
          f"{corpus.feats[0].shape[1]} (+ deltas), loaded in {time.time() - t:.0f} s", flush=True)

    guard = HeatGuard(args.max_cpu_temp, args.max_gpu_temp, device.type == "cuda")
    results = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    results.update({"dataset": "LIBRAS-EQT-UECE (Zenodo 21398895, CC BY-NC 4.0), landmarks",
                    "targets": ("Portuguese words from label_char (the release has no Libras glosses)"
                                if args.target == "words" else
                                "pseudo-glosses derived from label_char by continuous/gloss.py (draft)"),
                    "n_recordings": len(corpus.entries), "missing_landmarks": corpus.missing,
                    "hand_only_recordings": corpus.source.count("hand"), "env": env_info(device),
                    "settings": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}})
    results.setdefault("splits", {})
    for name in names:
        results["splits"][name] = run_split(name, corpus, args, device, guard)
        for key, group in (("signer_independent", SIGNER_SPLITS),
                           ("unseen_folds", sorted(s for s in results["splits"] if s.startswith("unseen-")))):
            done = [s for s in group if s in results["splits"]]
            if done:
                ws = [results["splits"][s]["test"]["wer_greedy"] for s in done]
                results[key] = {"folds": done, "wer_greedy_mean": float(np.mean(ws)),
                                "wer_greedy_std": float(np.std(ws))}
        results["heat"] = guard.summary()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nsaved {args.out}; heat: {guard.summary()}")
    print("\nsummary (test, greedy):")
    for n, r in results["splits"].items():
        t = r["test"]
        print(f"  {n:10s} WER {t['wer_greedy']:6.1%}   phrase-list acc {t['phrase_list_acc']:6.1%}   "
              f"intent acc {t.get('intent_acc_phrase_list', float('nan')):6.1%}")
    return results


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
