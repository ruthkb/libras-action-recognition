"""Steps 1-5 with the ORIGINAL 2015 C++ code (handtld + motld), then the repository's HOG + SVM (steps 6-7).

Needs the Docker image built from original_cpp/ (see original_cpp/README.md):

    python scripts/run_motld.py --jobs 6
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common.dataset import CACHE, RESULTS, VIDEOS, index, labels, save_json  # noqa: E402
from original.train_eval import evaluate, hog_features  # noqa: E402

OUT = CACHE / "original_cpp" / "trajectories"
IMAGE = "handtld2015"


def run_one(sample):
    out = OUT / f"{sample.key}.png"
    if out.exists():
        return sample.key, None
    rel = sample.abspath.relative_to(VIDEOS).as_posix()
    cmd = ["docker", "run", "--rm", "-e", "OMP_NUM_THREADS=2", "-v", f"{VIDEOS}:/videos:ro", "-v", f"{OUT}:/out", IMAGE,
           f"/videos/{rel}", f"/out/{out.name}"]
    for attempt in range(2):
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0 and out.exists():
            return sample.key, p.stdout.strip()
    return sample.key, f"FAILED rc={p.returncode}: {p.stderr.strip()[-300:]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="minds")
    ap.add_argument("--jobs", type=int, default=6)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    samples = index(args.source)
    classes = labels(samples)
    t0 = time.time()
    with ThreadPoolExecutor(args.jobs) as ex:
        for i, (key, msg) in enumerate(ex.map(run_one, samples), 1):
            if msg:
                print(f"[{i}/{len(samples)}] {key}: {msg}", flush=True)
    print(f"extraction wall time {time.time() - t0:.0f} s")

    missing = [s.key for s in samples if not (OUT / f"{s.key}.png").exists()]
    if missing:
        sys.exit(f"{len(missing)} trajectories missing, e.g. {missing[:3]}")

    X = np.stack([hog_features(cv2.imread(str(OUT / f"{s.key}.png"), cv2.IMREAD_GRAYSCALE)) for s in samples])
    y = np.array([classes.index(s.sign) for s in samples])
    res = {"pipeline": "original-2015-cpp-motld + rebuild HOG/SVM", "source": args.source, "classes": classes,
           "n_videos": len(samples)}
    for protocol in ("signer", "random"):
        res[protocol] = evaluate(samples, X, y, classes, protocol)
        print(f"{protocol}: mean {res[protocol]['mean']:.1%} ± {res[protocol]['std']:.1%}")
    save_json(res, RESULTS / f"original_cpp_{args.source}.json")


if __name__ == "__main__":
    main()
