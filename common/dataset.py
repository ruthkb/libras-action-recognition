"""Dataset index and data splits shared by `original/` and `modern/`.

Both pipelines read the same video index and the same folds, so their numbers are comparable to each other
(but not to the 2015 numbers, which came from a different, lost dataset; see METHOD.md).

Expected layout (created by scripts/fetch_minds_libras.py or scripts/record_webcam.py):

    data/videos/<source>/<signer>/<sign>/<take>.mp4

`signer` is any id (e.g. "s01"); `sign` is the class label (Portuguese word, ASCII, lower case).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"
VIDEOS = DATA / "videos"
CACHE = DATA / "cache"
RESULTS = REPO / "results"

# The 2015 protocol: 5 people x 10 words x 5 takes = 250 videos, 5-fold CV.
# MINDS-Libras (CC BY 4.0) shares none of the original words, so we take 10 of its 20 signs.
# They are chosen up front, alphabetically, so nothing was picked after looking at results.
# Signers 1, 2, 5, 6, 8 are the first five with all 20 signs x 5 takes
# (3, 4 and 9 have gaps; 7 has extra takes).
MINDS_SIGNS = [
    "acontecer", "aluno", "amarelo", "america", "aproveitar",
    "bala", "banco", "banheiro", "barulho", "cinco",
]
MINDS_SIGNERS = ["01", "02", "05", "06", "08"]


@dataclass(frozen=True)
class Sample:
    path: str      # relative to the repo
    source: str
    signer: str
    sign: str
    take: str

    @property
    def abspath(self) -> Path:
        return REPO / self.path

    @property
    def key(self) -> str:
        return f"{self.source}__{self.signer}__{self.sign}__{self.take}"


def index(source: str = "minds", signs: list[str] | None = None) -> list[Sample]:
    root = VIDEOS / source
    out = []
    for p in sorted(root.glob("*/*/*")):
        if p.suffix.lower() not in {".mp4", ".avi", ".mov", ".mkv"}:
            continue
        signer, sign = p.parts[-3], p.parts[-2]
        if signs and sign not in signs:
            continue
        out.append(Sample(p.relative_to(REPO).as_posix(), source, signer, sign, p.stem))
    if not out:
        raise SystemExit(f"No videos under {root}. Run scripts/fetch_minds_libras.py or scripts/record_webcam.py first.")
    return out


def labels(samples: list[Sample]) -> list[str]:
    return sorted({s.sign for s in samples})


def folds(samples: list[Sample], protocol: str, k: int = 5, seed: int = 2015) -> list[list[int]]:
    """Return k lists of validation indices.

    signer  - leave-one-signer-out when there are k signers (signer-independent; the honest test).
    random  - stratified by class, signers mixed across folds (what a 2015-style random split gives).
    """
    if protocol == "signer":
        signers = sorted({s.signer for s in samples})
        groups = [signers[i::k] for i in range(k)]
        return [[i for i, s in enumerate(samples) if s.signer in g] for g in groups]
    if protocol == "random":
        rng = random.Random(seed)
        fold_of: dict[int, int] = {}
        for c in labels(samples):
            idx = [i for i, s in enumerate(samples) if s.sign == c]
            rng.shuffle(idx)
            for j, i in enumerate(idx):
                fold_of[i] = j % k
        return [[i for i in range(len(samples)) if fold_of[i] == f] for f in range(k)]
    raise ValueError(protocol)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=lambda o: asdict(o)), encoding="utf-8")
