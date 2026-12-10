"""Steps 6-7 alone, on the REAL 2015 trajectory images (the 250 PNGs that survived in Drive, folder "result").

This isolates the HOG + SVM half of the pipeline from tracking and data. Put the images under
data/traj2015/result/<class>/<NN>.png (10 class folders x 25 images; they are not committed).

    python scripts/eval_2015_trajectories.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402

from common.dataset import DATA, RESULTS, save_json  # noqa: E402
from original.train_eval import hog_features, svm  # noqa: E402

ROOT = DATA / "traj2015" / "result"

FEATURES = {
    # The rebuild's own features. The 2015 images are dark-on-light 256x256, so they are inverted first.
    "rebuild_hog": lambda im: hog_features(255 - im),
    # OpenCV's default HOGDescriptor (64x128 window), which the 2015 C++ code most likely used.
    "opencv_default_hog": lambda im: cv2.HOGDescriptor().compute(cv2.resize(im, (64, 128))).ravel(),
}


def main():
    classes = sorted(p.name for p in ROOT.iterdir() if p.is_dir())
    X0, y, take = [], [], []
    for k, c in enumerate(classes):
        for p in sorted((ROOT / c).glob("*.png")):
            X0.append(cv2.imread(str(p), cv2.IMREAD_GRAYSCALE))
            y.append(k)
            take.append(int(p.stem))
    y, take = np.array(y), np.array(take)
    print(f"{len(y)} images, {len(classes)} classes, shape {X0[0].shape}")

    res = {"classes": classes, "n": len(y)}
    for name, feat in FEATURES.items():
        X = np.stack([feat(im) for im in X0])
        res[name] = {}
        splits = {
            "random": [v for _, v in StratifiedKFold(5, shuffle=True, random_state=2015).split(X, y)],
            # takes 01-05, 06-10, ... per class: by person, IF the files were numbered person by person (unknown)
            "blocks_of_5": [np.where((take - 1) // 5 == b)[0] for b in range(5)],
        }
        for proto, folds in splits.items():
            accs = []
            for val in folds:
                tr = np.setdiff1d(np.arange(len(y)), val)
                accs.append(float((svm().fit(X[tr], y[tr]).predict(X[val]) == y[val]).mean()))
            res[name][proto] = {"folds": accs, "mean": float(np.mean(accs))}
            print(f"{name:20s} {proto:12s} {np.mean(accs):.1%}  " + " ".join(f"{a:.0%}" for a in accs))
    save_json(res, RESULTS / "hog_svm_on_2015_trajectories.json")


if __name__ == "__main__":
    main()
