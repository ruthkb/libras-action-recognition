"""Build results/COMPARISON.md from the JSON files written by the two train_eval scripts and the benchmark.

    python scripts/compare.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.dataset import RESULTS  # noqa: E402


def load(name):
    p = RESULTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(r):
    return f"{100 * r['mean']:.1f} % ± {100 * r['std']:.1f}" if r else "n/a"


def folds(r):
    return " / ".join(f"{100 * a:.0f}" for a in r["folds"]) if r else ""


def main(source="minds"):
    o, m, lat = load(f"original_{source}.json"), load(f"modern_{source}.json"), load(f"latency_{source}.json")
    lines = [f"# Comparison on `{source}`", "",
             f"{o['n_videos']} videos, {len(o['classes'])} classes: {', '.join(o['classes'])}.", "",
             "| | 2015 (reported, lost dataset) | Original pipeline, reimplemented | Modern pipeline |",
             "|---|---|---|---|",
             "| Method | BG subtraction + arm heuristics + TLD → trajectory image → HOG + RBF SVM "
             "| same, rebuilt in Python | MediaPipe hand/pose landmarks → bidirectional GRU |",
             "| Data | 5 people × 10 words × 5 takes = 250, own recordings | same shape, MINDS-Libras | same videos and folds |",
             f"| Accuracy, 5-fold by signer (unseen person) | not reported | **{pct(o['signer'])}** | **{pct(m['signer'])}** |",
             f"| Folds by signer | | {folds(o['signer'])} | {folds(m['signer'])} |",
             f"| Accuracy, 5-fold random (people mixed) | 89.2 % (90/86/86/86/98)¹ | **{pct(o['random'])}** | **{pct(m['random'])}** |",
             f"| Folds random | | {folds(o['random'])} | {folds(m['random'])} |"]
    if lat:
        lo, lm = lat["original"], lat["modern"]
        lines += [
            f"| Per-frame latency (CPU, steady state) | \"real time\" (no figure) | {lo['ms_per_frame']:.0f} ms ({lo['fps']:.1f} fps) "
            f"| {lm['ms_per_frame']:.0f} ms ({lm['fps']:.1f} fps) |",
            f"| Classification at end of sign | | {lo['ms_per_sign_classify']:.0f} ms (HOG + SVM) | {lm['ms_per_sign_classify']:.0f} ms (GRU) |"]
    lines += [
        f"| Batch feature extraction (parallel workers on a memory-starved laptop) | | ~{o['extraction_ms_per_frame_single_thread_in_pool'] / 1000:.1f} s per frame per worker, "
        f"6 workers (TLD dominates) | ~{m['landmarks_ms_per_frame_incl_model_load'] / 1000:.1f} s per frame per worker, 3 workers |",
        f"| Training | | SVM + 3x3 grid search: {o['svm_fit_seconds']:.0f} s on 250 clips "
        f"| {m['params'] / 1e3:.0f} k-parameter GRU, 100 epochs: ~{m['train_seconds_per_fold']:.0f} s per fold |",
        "| Data needed | 25 takes per word, static background, signer still for the first 50 frames "
        "| same constraints | no background or warm-up constraint; pretrained hand/pose detectors carry most of the load |",
        "",
        "¹ The 2015 split is not documented as random or by person (METHOD.md). The two protocols are run here so",
        "both readings can be compared. **The 2015 numbers are not comparable with these: different signers, words,",
        "cameras and backgrounds.**",
    ]
    if lat:
        lines += ["", f"Latency machine: {lat['machine']}; {len(lat['videos'])} videos, {lat['frames']} frames."]
    out = RESULTS / "COMPARISON.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main(*sys.argv[1:])
