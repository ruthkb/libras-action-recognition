"""Diagnostics for the continuous experiment: what kind of errors, for whom, on which sentences.

    python -m continuous.diagnose --from-checkpoints data/uece/runs --tag round1    # re-evaluate saved models
    python -m continuous.diagnose results/continuous/concat                          # analyse saved predictions

``--from-checkpoints`` loads every ``<split>.pt`` in the folder (the first round saved them in data/uece/runs/),
rebuilds the same test split, writes every prediction to results/continuous/<tag>/<split>.predictions.jsonl and
then analyses them. It needs the dataset (data/uece) but no training: a few minutes on the GPU.

The analysis reads ``*.predictions.jsonl`` and writes ``<folder>_diagnostics.json`` next to the folder:

* WER, its substitutions / deletions / insertions, and WER on content words only (articles etc. removed);
* WER per signer and per sentence (the worst and best sentences);
* the most frequent word substitutions and, for the 44 single signs, which sign was confused with which;
* **copies**: outputs that are exactly another known label. A model that memorised whole sentences writes the
  sentence it knows instead of the one it saw; this fraction measures that directly;
* accuracy of the meaning (intent, continuous/gloss.py) from phrase-list and nearest-label decoding;
* with the dataset at hand, how often each signer's hands go undetected.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from common.dataset import RESULTS
from continuous.gloss import GLOSS, intent_of, to_gloss
from continuous.uece import UECE


def align(ref: list, hyp: list):
    """Levenshtein alignment: (substitutions, deletions, insertions, [(ref_word, hyp_word) substituted])."""
    n, m = len(ref), len(hyp)
    D = np.zeros((n + 1, m + 1), int)
    D[:, 0], D[0, :] = range(n + 1), range(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, s, d, ins, pairs = n, m, 0, 0, 0, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                s += 1
                pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            d, i = d + 1, i - 1
        else:
            ins, j = ins + 1, j - 1
    return s, d, ins, pairs


def _content(seq):
    return [w for w in seq if GLOSS.get(w, w) != ""]


def analyse(preds: list[dict], known_labels: set[str] | None = None, target: str = "words") -> dict:
    """known_labels: every label of the dataset, in the same token space as 'ref' (words or pseudo-glosses)."""
    refs = [p["ref"].split() for p in preds]
    hyps = [p["greedy"].split() for p in preds]
    N = sum(len(r) for r in refs)
    S = Dl = I = 0
    subs = Counter()
    by_signer, by_label = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0, 0])
    for p, r, h in zip(preds, refs, hyps):
        s, d, i, pairs = align(r, h)
        S, Dl, I = S + s, Dl + d, I + i
        subs.update(pairs)
        by_signer[p["signer"]][0] += s + d + i
        by_signer[p["signer"]][1] += len(r)
        bl = by_label[p["label"]]
        bl[0], bl[1], bl[2] = bl[0] + s + d + i, bl[1] + len(r), bl[2] + 1
    out = {"n": len(preds), "ref_tokens": N, "wer": (S + Dl + I) / max(N, 1),
           "substitutions": S / max(N, 1), "deletions": Dl / max(N, 1), "insertions": I / max(N, 1),
           "sentence_accuracy": float(np.mean([r == h for r, h in zip(refs, hyps)]))}
    if target == "words":
        cr, ch = [_content(r) for r in refs], [_content(h) for h in hyps]
        cs = sum(sum(align(r, h)[:3]) for r, h in zip(cr, ch))
        out["wer_content"] = cs / max(sum(len(r) for r in cr), 1)
    out["wer_by_signer"] = {k: v[0] / max(v[1], 1) for k, v in sorted(by_signer.items())}
    lab = sorted(((v[0] / max(v[1], 1), k, v[2]) for k, v in by_label.items()), reverse=True)
    out["worst_labels"] = [{"label": k, "wer": w, "n": n} for w, k, n in lab[:15]]
    out["best_labels"] = [{"label": k, "wer": w, "n": n} for w, k, n in lab[::-1][:10]]
    out["top_substitutions"] = [{"ref": a, "hyp": b, "count": c} for (a, b), c in subs.most_common(20)]
    single = Counter((p["ref"], p["greedy"]) for p, r in zip(preds, refs)
                     if len(p["label"].split()) == 1 and p["ref"] != p["greedy"])
    out["single_sign_confusions"] = [{"ref": a, "hyp": b, "count": c} for (a, b), c in single.most_common(20)]
    if known_labels:
        wrong = [(p, h) for p, r, h in zip(preds, refs, hyps) if r != h]
        copies = [p for p, h in wrong if " ".join(h) in known_labels]
        out["wrong_outputs_that_are_another_label"] = len(copies) / max(len(wrong), 1)
        out["copy_examples"] = [{"ref": p["ref"], "greedy": p["greedy"]} for p in copies[:10]]
    for key in ("phrase_list", "nearest_label"):
        if all(key in p for p in preds):
            if key == "phrase_list":
                out["phrase_list_accuracy"] = float(np.mean([p["phrase_list"] == p["ref"] for p in preds]))
            else:
                out["intent_accuracy_nearest_label"] = float(np.mean(
                    [intent_of(p["nearest_label"].split()) == p["intent"] for p in preds]))
    return out


def load_predictions(folder: Path) -> dict[str, list[dict]]:
    out = {}
    for f in sorted(folder.glob("*.predictions.jsonl")):
        out[f.name.split(".")[0]] = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return out


def known_label_sets(root: Path) -> dict[str, set[str]] | None:
    try:
        from continuous.uece import load_annotations
        E = load_annotations(root)
    except (OSError, ValueError):
        return None
    words = {e.words for e in E}
    return {"words": {" ".join(w) for w in words}, "gloss": {" ".join(to_gloss(w)) for w in words}}


def hand_detection(root: Path) -> dict:
    """Fraction of frames without a detected hand, per signer and hand slot (needs the dataset)."""
    from continuous.uece import build_corpus
    corpus = build_corpus(root, fetch=False)
    acc = defaultdict(lambda: np.zeros(3))
    for e, f in zip(corpus.entries, corpus.feats):
        flags = f[:, 140:142]                         # presence flags of the modern/ layout (see uece.to_features)
        acc[e.signer] += [len(f), (flags[:, 0] == 0).sum(), (flags[:, 1] == 0).sum()]
    return {s: {"frames": int(v[0]), "no_hand_slot0": v[1] / v[0], "no_hand_slot1": v[2] / v[0]}
            for s, v in sorted(acc.items())}


def from_checkpoints(ckpt_dir: Path, tag: str, root: Path, device_name: str = "auto",
                     out_root: Path = RESULTS / "continuous") -> Path:
    import torch
    from torch.utils.data import DataLoader
    from continuous.model import SentenceCTC
    from continuous.train import Sequences, collate, evaluate, targets_for, write_predictions
    from continuous.uece import build_corpus, split

    device = torch.device("cuda" if device_name == "auto" and torch.cuda.is_available() else
                          ("cpu" if device_name == "auto" else device_name))
    corpus = build_corpus(root, fetch=False)
    out_dir = out_root / tag
    for ck in sorted(ckpt_dir.glob("*.pt")):
        name = ck.stem
        c = torch.load(ck, map_location="cpu", weights_only=False)
        a = c["args"]
        target, context = a.get("target", "words"), a.get("context", "bigru")
        tgt = targets_for(corpus, target)
        vocab = c["vocab"]
        w2i = {w: i + 1 for i, w in enumerate(vocab)}
        i2w = {i: w for w, i in w2i.items()}
        model = SentenceCTC(c["in_dim"], len(vocab), d=a["dim"], hidden=a["hidden"], layers=a["layers"],
                            context=context).to(device)
        model.load_state_dict(c["state"])
        parts = split(corpus, name, seed=a.get("seed", 0))
        ds = Sequences(corpus, parts["test"], w2i, tgt, False)
        dl = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)
        labels = {}
        for e, t in zip(corpus.entries, tgt):
            labels.setdefault(tuple(t), e.words)
        amp = device.type == "cuda"
        res, preds = evaluate(model, dl, corpus, tgt, i2w, device, amp, beam_width=a.get("beam", 10),
                              labels=labels, dump=True)
        write_predictions(out_dir / f"{name}.predictions.jsonl", preds)
        print(f"  {name}: WER {res['wer_greedy']:.1%}, phrase-list {res['phrase_list_acc']:.1%}, "
              f"intent {res['intent_acc_phrase_list']:.1%}", flush=True)
    return out_dir


def report(folder: Path, root: Path, with_hands: bool) -> dict:
    known = known_label_sets(root)
    out = {"folder": str(folder), "splits": {}}
    for name, preds in load_predictions(folder).items():
        target = "words" if all(w in GLOSS for p in preds for w in p["ref"].split()) else "gloss"
        out["splits"][name] = analyse(preds, known[target] if known else None, target)
        out["splits"][name]["target"] = target
    if with_hands:
        out["hand_detection"] = hand_detection(root)
    dest = folder.parent / f"{folder.name}_diagnostics.json"
    dest.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'split':12s} {'WER':>6s} {'sub':>5s} {'del':>5s} {'ins':>5s} {'content':>8s} {'sent.ok':>8s} "
          f"{'copies':>7s}")
    for n, r in out["splits"].items():
        print(f"{n:12s} {r['wer']:6.1%} {r['substitutions']:5.1%} {r['deletions']:5.1%} {r['insertions']:5.1%} "
              f"{r.get('wer_content', float('nan')):8.1%} {r['sentence_accuracy']:8.1%} "
              f"{r.get('wrong_outputs_that_are_another_label', float('nan')):7.1%}")
    print(f"\nsaved {dest}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", type=Path, help="folder with *.predictions.jsonl")
    ap.add_argument("--from-checkpoints", type=Path, help="re-evaluate every <split>.pt in this folder first")
    ap.add_argument("--tag", default="round1", help="name for the re-evaluated predictions (results/continuous/<tag>)")
    ap.add_argument("--root", type=Path, default=UECE, help="dataset folder (annotations, landmarks)")
    ap.add_argument("--hands", action="store_true", help="also measure hand detection per signer (needs the data)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "continuous",
                    help="where re-evaluated predictions go (<out-dir>/<tag>/)")
    args = ap.parse_args(argv)
    folder = args.folder
    if args.from_checkpoints:
        folder = from_checkpoints(args.from_checkpoints, args.tag, args.root, args.device, args.out_dir)
    if folder is None:
        ap.error("give a predictions folder or --from-checkpoints")
    report(folder, args.root, args.hands)
    return 0


if __name__ == "__main__":
    sys.exit(main())
