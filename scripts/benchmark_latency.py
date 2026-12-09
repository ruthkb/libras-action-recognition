"""Steady-state latency of both pipelines on the same videos, one process, CPU only.

Per-frame cost excludes model loading. Per-sign cost is the extra work at the end of a sign (HOG+SVM, or GRU).

    python scripts/benchmark_latency.py --n 5
"""
from __future__ import annotations

import argparse
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2  # noqa: E402
import torch  # noqa: E402

from common.dataset import RESULTS, index, save_json  # noqa: E402
from translate import Modern, Original, W, H  # noqa: E402


def frames_of(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        out.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    return out


def bench(clf, videos):
    per_frame, per_sign, n = 0.0, 0.0, 0
    for frames in videos:
        clf.reset()
        t = time.perf_counter()
        for f in frames:
            clf.step(f)
        per_frame += time.perf_counter() - t
        n += len(frames)
        t = time.perf_counter()
        clf.classify()
        per_sign += time.perf_counter() - t
    return {"ms_per_frame": 1000 * per_frame / n, "fps": n / per_frame, "ms_per_sign_classify": 1000 * per_sign / len(videos)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="minds")
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()
    torch.set_num_threads(4)
    samples = index(args.source)[:: max(1, len(index(args.source)) // args.n)][: args.n]
    videos = [frames_of(s.abspath) for s in samples]
    res = {"machine": f"{platform.processor()} ({os.cpu_count()} logical CPUs), CPU only",
           "videos": [s.key for s in samples], "frames": sum(map(len, videos))}
    for name, cls in (("original", Original), ("modern", Modern)):
        clf = cls(args.source)
        clf.reset()
        for f in videos[0][:5]:  # warm-up (first calls allocate and JIT)
            clf.step(f)
        clf.classify()
        res[name] = bench(clf, videos)
        print(name, {k: round(v, 1) for k, v in res[name].items()})
    save_json(res, RESULTS / f"latency_{args.source}.json")


if __name__ == "__main__":
    main()
