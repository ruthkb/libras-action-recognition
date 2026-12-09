"""2015 pipeline, steps 6-7: HOG on the trajectory image + RBF SVM, 5-fold cross-validation.

REIMPLEMENTATION from the written description (METHOD.md); HOG and SVM hyper-parameters were not recorded in 2015.

    python -m original.train_eval                 # extract trajectories (cached), then evaluate both protocols
    python -m original.train_eval --workers 10
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
from skimage.feature import hog
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from common.dataset import CACHE, RESULTS, Sample, folds, index, labels, save_json
from original.pipeline import video_to_trajectory

TRAJ_DIR = CACHE / "original" / "trajectories"
HOG_SIZE = (160, 90)  # [assumption] resize of the 1280x720 trajectory image before HOG


def hog_features(traj: np.ndarray) -> np.ndarray:
    # Thicken first so 2 px lines survive the 8x downscale. [assumption]
    traj = cv2.dilate(traj, np.ones((5, 5), np.uint8))
    small = cv2.resize(traj, HOG_SIZE, interpolation=cv2.INTER_AREA)
    return hog(small, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")


def _extract(sample: Sample) -> tuple[str, float, int]:
    out = TRAJ_DIR / f"{sample.key}.png"
    if out.exists():
        return sample.key, 0.0, 0
    t = time.perf_counter()
    traj, n = video_to_trajectory(str(sample.abspath))
    dt = time.perf_counter() - t
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), traj)
    return sample.key, dt, n


def _single_thread():
    cv2.setNumThreads(1)  # one OpenCV thread per worker process; parallelism comes from the pool


def extract_all(samples: list[Sample], workers: int) -> dict:
    timings = {"seconds": 0.0, "frames": 0}
    with ProcessPoolExecutor(workers, initializer=_single_thread) as ex:
        for i, (key, dt, n) in enumerate(ex.map(_extract, samples), 1):
            timings["seconds"] += dt
            timings["frames"] += n
            if n:
                print(f"[{i}/{len(samples)}] {key}: {n} frames, {1000 * dt / max(n, 1):.0f} ms/frame", flush=True)
    return timings


def svm():
    # RBF kernel [M]; C and gamma searched inside the training folds [assumption]
    grid = {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 1e-4, 1e-3]}
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
    return GridSearchCV(model, grid, cv=StratifiedKFold(3, shuffle=True, random_state=0), n_jobs=-1)


def evaluate(samples, X, y, classes, protocol):
    per_fold, cm = [], np.zeros((len(classes), len(classes)), int)
    for f, val in enumerate(folds(samples, protocol)):
        tr = np.setdiff1d(np.arange(len(samples)), val)
        clf = svm().fit(X[tr], y[tr])
        pred = clf.predict(X[val])
        acc = float((pred == y[val]).mean())
        per_fold.append(acc)
        cm += confusion_matrix(y[val], pred, labels=range(len(classes)))
        print(f"  {protocol} fold {f + 1}: {acc:.1%} ({len(val)} val)  best {clf.best_params_}")
    return {"folds": per_fold, "mean": float(np.mean(per_fold)), "std": float(np.std(per_fold)),
            "confusion": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="minds")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    samples = index(args.source)
    classes = labels(samples)
    print(f"{len(samples)} videos, {len(classes)} classes, {len({s.signer for s in samples})} signers")
    timings = extract_all(samples, args.workers)

    t = time.perf_counter()
    X = np.stack([hog_features(cv2.imread(str(TRAJ_DIR / f"{s.key}.png"), cv2.IMREAD_GRAYSCALE)) for s in samples])
    hog_ms = 1000 * (time.perf_counter() - t) / len(samples)
    y = np.array([classes.index(s.sign) for s in samples])
    print(f"HOG: {X.shape[1]} dims, {hog_ms:.1f} ms/video")

    res = {"pipeline": "original-2015-reimplementation", "source": args.source, "classes": classes,
           "n_videos": len(samples), "hog_dims": int(X.shape[1]), "hog_ms_per_video": hog_ms}
    if timings["frames"]:
        res["extraction_ms_per_frame_single_thread_in_pool"] = 1000 * timings["seconds"] / timings["frames"]
    for protocol in ("signer", "random"):
        res[protocol] = evaluate(samples, X, y, classes, protocol)
        print(f"{protocol}: mean {res[protocol]['mean']:.1%} ± {res[protocol]['std']:.1%}")

    # classifier on all data, for translate.py
    t = time.perf_counter()
    final = svm().fit(X, y)
    res["svm_fit_seconds"] = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(100):
        final.predict(X[:1])
    res["svm_predict_ms"] = 10 * (time.perf_counter() - t)
    model_path = CACHE / "original" / f"svm_{args.source}.joblib"
    joblib.dump({"model": final, "classes": classes}, model_path)

    out = RESULTS / f"original_{args.source}.json"
    save_json(res, out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
