"""Modern pipeline: MediaPipe landmarks -> small bidirectional GRU. Same videos and same folds as original/.

    python -m modern.train_eval
    python -m modern.train_eval --workers 4 --epochs 100
"""
from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn

from common.dataset import CACHE, RESULTS, Sample, folds, index, labels, save_json
from modern.landmarks import FEAT_DIM, normalise

LM_DIR = CACHE / "modern" / "landmarks"
T = 32  # frames after resampling (MINDS signs are ~100 frames at 30 fps)


def _extract(sample: Sample):
    out = LM_DIR / f"{sample.key}.npy"
    if out.exists():
        return sample.key, 0.0, 0
    from modern.landmarks import video_to_landmarks
    t = time.perf_counter()
    seq = video_to_landmarks(str(sample.abspath))
    dt = time.perf_counter() - t
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, seq)
    return sample.key, dt, len(seq)


def resample(seq: np.ndarray, t: int = T) -> np.ndarray:
    idx = np.linspace(0, len(seq) - 1, t)
    lo, hi = np.floor(idx).astype(int), np.ceil(idx).astype(int)
    w = (idx - lo)[:, None]
    return (1 - w) * seq[lo] + w * seq[hi]


class SignGRU(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(FEAT_DIM, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(0.2))
        self.gru = nn.GRU(hidden, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.head(h.mean(dim=1))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Small random scale, shift and time-warp, applied to the xy coordinates."""
    b = x.shape[0]
    scale = 1 + 0.1 * torch.randn(b, 1, 1)
    shift = 0.1 * torch.randn(b, 1, 1)
    x = x.clone()
    coords = x[..., :-2]
    x[..., :-2] = torch.where(coords != 0, coords * scale + shift, coords)
    # time warp: resample with a random monotonic grid
    grid = torch.sort(torch.rand(b, T), dim=1).values * 0.3 + torch.linspace(0, 0.7, T)
    idx = (grid / grid[:, -1:] * (T - 1)).round().long().clamp(0, T - 1)
    return torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[2]))


def train(Xtr, ytr, n_classes, epochs, seed=0):
    torch.manual_seed(seed)
    model = SignGRU(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=epochs * ((len(Xtr) + 31) // 32))
    X, y = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.long)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(X)).split(32):
            opt.zero_grad()
            loss = lossf(model(augment(X[b])), y[b])
            loss.backward()
            opt.step()
            sched.step()
    return model.eval()


def predict(model, X):
    with torch.no_grad():
        return model(torch.tensor(X)).argmax(1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="minds")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=100)
    args = ap.parse_args()
    torch.set_num_threads(max(1, os.cpu_count() // 2))

    samples = index(args.source)
    classes = labels(samples)
    print(f"{len(samples)} videos, {len(classes)} classes")
    secs = frames = 0
    with ProcessPoolExecutor(args.workers) as ex:
        for i, (key, dt, n) in enumerate(ex.map(_extract, samples), 1):
            secs, frames = secs + dt, frames + n
            if n:
                print(f"[{i}/{len(samples)}] {key}: {n} frames, {1000 * dt / n:.0f} ms/frame", flush=True)

    X = np.stack([resample(normalise(np.load(LM_DIR / f"{s.key}.npy"))) for s in samples]).astype(np.float32)
    y = np.array([classes.index(s.sign) for s in samples])

    res = {"pipeline": "modern-mediapipe-gru", "source": args.source, "classes": classes,
           "n_videos": len(samples), "epochs": args.epochs,
           "params": sum(p.numel() for p in SignGRU(len(classes)).parameters())}
    if frames:
        res["landmarks_ms_per_frame_incl_model_load"] = 1000 * secs / frames
    for protocol in ("signer", "random"):
        per_fold, cm = [], np.zeros((len(classes), len(classes)), int)
        for f, val in enumerate(folds(samples, protocol)):
            tr = np.setdiff1d(np.arange(len(samples)), val)
            t = time.perf_counter()
            model = train(X[tr], y[tr], len(classes), args.epochs, seed=f)
            fit = time.perf_counter() - t
            pred = predict(model, X[val])
            acc = float((pred == y[val]).mean())
            per_fold.append(acc)
            cm += confusion_matrix(y[val], pred, labels=range(len(classes)))
            print(f"  {protocol} fold {f + 1}: {acc:.1%}  (train {fit:.0f} s)", flush=True)
        res[protocol] = {"folds": per_fold, "mean": float(np.mean(per_fold)), "std": float(np.std(per_fold)),
                         "confusion": cm.tolist()}
        res.setdefault("train_seconds_per_fold", fit)
        print(f"{protocol}: mean {res[protocol]['mean']:.1%} ± {res[protocol]['std']:.1%}")

    final = train(X, y, len(classes), args.epochs)
    t = time.perf_counter()
    for i in range(100):
        predict(final, X[i % len(X)][None])
    res["gru_predict_ms"] = 10 * (time.perf_counter() - t)
    torch.save({"state": final.state_dict(), "classes": classes}, CACHE / "modern" / f"gru_{args.source}.pt")

    out = RESULTS / f"modern_{args.source}.json"
    save_json(res, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
