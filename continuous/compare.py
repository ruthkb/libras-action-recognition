"""Compare the round-2 experiments on one scale.

The ``gloss`` model is scored on pseudo-glosses and the others on Portuguese words, so the error rates training prints
cannot be compared. Here every output and every reference becomes pseudo-glosses first (continuous/gloss.py).

    python -m continuous.compare results/continuous            # folders base/ concat/ gloss/ conv/ with predictions

For each experiment, on new sentences (mean of the three ``unseen`` folds) and on known ones (``official``):
gloss error rate, sentences fully right, wrong outputs that are exactly another known sentence ("copies"), and right
intent through the nearest known sentence, with and without the sentence itself among them. Differences between
experiments get a 95 % interval by resampling whole sentences (recordings of one sentence are not independent). It
does not cover the luck of one training run: each experiment was trained once, with one seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common.dataset import RESULTS
from continuous import ctc
from continuous.gloss import intent_of, nearest, to_gloss
from continuous.uece import UECE, load_annotations

EXPERIMENTS = ("base", "concat", "gloss", "conv")
FOLDS = ("unseen-0", "unseen-1", "unseen-2")
PAIRS = (("concat", "base"), ("gloss", "base"), ("conv", "base"), ("gloss", "concat"), ("conv", "concat"))


def load(folder: Path, exp: str, split: str) -> list[dict]:
    """fileid, label (words), hyp (pseudo-glosses)."""
    out = []
    with open(folder / exp / f"{split}.predictions.jsonl", encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            hyp = p["greedy"].split()
            out.append({"fileid": p["fileid"], "label": tuple(p["label"].split()),
                        "hyp": tuple(hyp) if exp == "gloss" else to_gloss(tuple(hyp))})
    return out


def summarise(preds: list[dict], labels: list[tuple]) -> tuple[dict, dict]:
    known = {to_gloss(w) for w in labels}
    n, err, near = Counter(), defaultdict(lambda: [0, 0]), {}

    def intent(hyp, without):
        if (hyp, without) not in near:
            menu = [w for w in labels if w != without]
            near[hyp, without] = intent_of(menu[nearest(hyp, [to_gloss(w) for w in menu])])
        return near[hyp, without]

    by_len = defaultdict(lambda: [0, 0])
    for p in preds:
        ref, hyp = to_gloss(p["label"]), p["hyp"]
        d = ctc.edit_distance(list(ref), list(hyp))
        for acc in (err[p["label"]], by_len["1" if len(ref) == 1 else "2-3" if len(ref) < 4 else "4+"]):
            acc[0] += d
            acc[1] += len(ref)
        n["exact"] += ref == hyp
        n["wrong"] += ref != hyp
        n["copy"] += ref != hyp and hyp in known
        n["negation"] += ("NÃO" in ref) != ("NÃO" in hyp)
        n["intent"] += intent(hyp, None) == intent_of(p["label"])
        n["intent_open"] += intent(hyp, p["label"]) == intent_of(p["label"])
    N = len(preds)
    return {"gloss_error_rate": sum(a for a, _ in err.values()) / sum(b for _, b in err.values()),
            "sentences_right": n["exact"] / N, "copies_among_wrong": n["copy"] / max(n["wrong"], 1),
            "negation_added_or_lost": n["negation"] / N,
            "intent_right": n["intent"] / N, "intent_right_sentence_unknown": n["intent_open"] / N,
            "error_by_number_of_glosses": {k: a / b for k, (a, b) in sorted(by_len.items())}}, dict(err)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, nargs="?", default=RESULTS / "continuous")
    ap.add_argument("--root", type=Path, default=UECE, help="UECE folder with annotations/")
    ap.add_argument("--out", type=Path, default=RESULTS / "continuous" / "round2_comparison.json")
    args = ap.parse_args(argv)
    labels = sorted({e.words for e in load_annotations(args.root)})
    exps = [e for e in EXPERIMENTS if (args.folder / e).is_dir()]
    res, err = {"scale": "pseudo-glosses", "new_sentences": {}, "known_sentences": {}, "folds": {}}, {}
    for split in (*FOLDS, "official"):
        ids = None
        for e in exps:
            preds = load(args.folder, e, split)
            this = [p["fileid"] for p in preds]
            assert ids in (None, this), f"{e}/{split}: not the same recordings as the other experiments"
            ids = this
            s, err[e, split] = summarise(preds, labels)
            if split == "official":
                s.pop("intent_right_sentence_unknown")
                res["known_sentences"][e] = s
            else:
                res["folds"].setdefault(e, []).append(s)
    for e in exps:
        res["new_sentences"][e] = {k: (float(np.mean([f[k] for f in res["folds"][e]])) if not isinstance(v, dict) else
                                       {b: float(np.mean([f[k][b] for f in res["folds"][e]])) for b in v})
                                   for k, v in res["folds"][e][0].items()}

    rng = np.random.default_rng(0)
    draws = []
    for _ in range(4000):
        draws.append({s: [list(err[exps[0], s])[i] for i in rng.integers(0, len(err[exps[0], s]), len(err[exps[0], s]))]
                      for s in FOLDS})

    def rate(e, pick):
        return np.mean([sum(err[e, s][k][0] for k in pick[s]) / sum(err[e, s][k][1] for k in pick[s]) for s in FOLDS])

    every = {s: list(err[exps[0], s]) for s in FOLDS}
    res["differences_new_sentences"] = {}
    for a, b in PAIRS:
        if a in exps and b in exps:
            d = [rate(a, p) - rate(b, p) for p in draws]
            res["differences_new_sentences"][f"{a} - {b}"] = {
                "mean": float(rate(a, every) - rate(b, every)), "ci95": [float(v) for v in np.percentile(d, [2.5, 97.5])]}
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for part in ("new_sentences", "known_sentences"):
        print(part)
        for e in exps:
            print(f"  {e:7s}" + "  ".join(f"{k} {v:.1%}" for k, v in res[part][e].items() if not isinstance(v, dict)),
                  {k: round(v, 2) for k, v in res[part][e]["error_by_number_of_glosses"].items()})
    for k, v in res["differences_new_sentences"].items():
        print(f"  {k}: {v['mean']:+.1%}  95 % [{v['ci95'][0]:+.1%}, {v['ci95'][1]:+.1%}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
