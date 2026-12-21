"""Gloss -> Portuguese from the UFPB text corpora: free, offline, no neural network (stage 2, backend ``compose``).

Data (text only, CC BY-SA 4.0; download by hand from Mendeley Data into data/ufpb_gloss/, never committed):

* ``pt_br2libras_gloss.csv``        doi 10.17632/ryj88ckjww.2, 127,349 pairs
* ``libras_bilingual_dataset.csv``  doi 10.17632/v7gyc4fvrc.1, 68,029 pairs, nearly all of them also in the first

    python -m continuous.ufpb prepare       # -> data/ufpb_gloss/pairs.jsonl (normalised, split by hash)
    python -m continuous.ufpb check-table   # what these corpora do with each UECE word vs continuous/gloss.py
    python -m continuous.ufpb evaluate      # held-out UFPB pairs and the UECE labels, from perfect glosses

``Composer`` counts, it does not train a network: one-to-one word alignment gives the Portuguese forms of each gloss, and
an interpolated trigram model picks the forms and the function words between them (beam search). The order of
the glosses is kept.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

from common.dataset import DATA
from continuous import ctc
from continuous.gloss import GLOSS, to_gloss
from continuous.uece import UECE, load_annotations

ROOT = DATA / "ufpb_gloss"
PAIRS = ROOT / "pairs.jsonl"
SOURCES = (("pt_br2libras_gloss.csv", "pt-br", "libras-gloss"), ("libras_bilingual_dataset.csv", "portuguese", "libras"))
SAME = {"MINHA": "MEU", "MINHAS": "MEU", "MEUS": "MEU", "SUA": "SEU", "E-MAIL": "EMAIL"}   # as in gloss.py
WORD = re.compile(r"\w+(?:-\w+)*")


def norm_gloss(text: str) -> tuple:
    """UFPB notation -> the token space of continuous/gloss.py: punctuation marks dropped, 'DOCUMENTO&PAPEL' (word
    and sense) -> DOCUMENTO, 'NÃO_TER' -> NÃO TER, '1S_PEDIR_2S' (who to whom) -> PEDIR."""
    out = []
    for t in re.sub(r"\bE[_ -]MAIL\b", "EMAIL", re.sub(r"\[[^\]]*\]", " ", text.upper())).split():
        for p in t.split("&")[0].split("_"):
            p = re.sub(r"[^\w-]", "", p)
            if p and not re.fullmatch(r"[123][SP]", p):
                out.append(SAME.get(p, p))
    return tuple(out)


def norm_pt(text: str) -> tuple:
    return tuple(WORD.findall(text.lower()))


def prepare(root: Path = ROOT, max_gloss: int = 14, max_pt: int = 22) -> dict:
    seen, n, stats = set(), 0, Counter()
    with open(root / "pairs.jsonl", "w", encoding="utf-8") as out:
        for name, p, g in SOURCES:
            with open(root / name, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    stats["read"] += 1
                    pt, gl = norm_pt(r[p] or ""), norm_gloss(r[g] or "")
                    if not gl or not pt or len(gl) > max_gloss or len(pt) > max_pt or len(pt) > 3 * len(gl) + 2:
                        stats["too long, empty or uneven"] += 1
                    elif pt in seen:                     # one pair per sentence, so no sentence is in two splits
                        stats["repeated sentence"] += 1
                    else:
                        seen.add(pt)
                        h = int(hashlib.sha256(" ".join(pt).encode()).hexdigest(), 16) % 100
                        part = "test" if h < 2 else "dev" if h < 4 else "train"
                        stats[part] += 1
                        out.write(json.dumps({"gloss": gl, "pt": pt, "part": part}, ensure_ascii=False) + "\n")
    return dict(stats)


def load(path: Path = PAIRS) -> dict[str, list]:
    out = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            out[d["part"]].append((tuple(d["gloss"]), tuple(d["pt"])))
    return out


class Composer:
    def __init__(self, pairs: list, rounds: int = 2):
        self._align(pairs, rounds)
        self._lm(pairs)
        self.word_bonus = 1.0

    def _align(self, pairs, rounds):
        """One-to-one links (competitive linking): each gloss takes at most one word, the most associated one first;
        words left over are the unsigned ones (articles, prepositions...). Later rounds score by earlier links."""
        cg, cw, co = Counter(), Counter(), Counter()
        for gl, pt in pairs:
            G, W = set(gl), set(pt)
            cg.update(G)
            cw.update(W)
            co.update((g, w) for g in G for w in W)
        cognate = lambda g, w: len(g) > 2 and g[:4].lower() == w[:4]
        dice = {k: 2 * n / (cg[k[0]] + cw[k[1]]) + (0.5 if cognate(*k) else 0.0) for k, n in co.items()}
        for _ in range(rounds):
            self.null, forms = Counter(), defaultdict(Counter)
            for gl, pt in pairs:
                cand = sorted(((dice.get((g, w), 0.0), -abs(i / len(gl) - j / len(pt)), i, j)
                               for i, g in enumerate(gl) for j, w in enumerate(pt)), reverse=True)
                gi, wj = set(), set()
                for d, _, i, j in cand:
                    if d < 0.02:
                        break
                    if i not in gi and j not in wj:
                        gi.add(i)
                        wj.add(j)
                        forms[gl[i]][pt[j]] += 1
                self.null.update(w for j, w in enumerate(pt) if j not in wj)
            links = {(g, w): k for g, ws in forms.items() for w, k in ws.items()}
            dice = {k: 2 * n / (cg[k[0]] + cw[k[1]]) + (0.1 if cognate(*k) else 0.0) for k, n in links.items()}
        self.total = Counter(w for _, pt in pairs for w in pt)
        self.kept = Counter({w: n - self.null[w] for w, n in self.total.items()})
        self.by_word = defaultdict(Counter)
        for g, ws in forms.items():
            for w, k in ws.items():
                self.by_word[w][g] += k
        self.forms = {}
        for g, ws in forms.items():
            z = sum(ws.values())
            self.forms[g] = [(w, math.log(k / z)) for w, k in ws.most_common(12) if k / z > 0.01]
        self.fill = [w for w, k in self.null.most_common(60) if k / self.total[w] > 0.5]

    def _lm(self, pairs):
        self.n1, self.n2, self.n3 = Counter(), Counter(), Counter()
        for _, pt in pairs:
            s = ("<s>", "<s>") + pt + ("</s>",)
            self.n1.update(s[1:])
            self.n2.update(zip(s, s[1:]))
            self.n3.update(zip(s, s[1:], s[2:]))
        self.N, self.V = sum(self.n1.values()), len(self.n1)

    def lp(self, a, b, c) -> float:
        p = 0.05 * (self.n1[c] + 0.5) / (self.N + 0.5 * self.V)
        if self.n1[b]:
            p += 0.35 * self.n2[b, c] / self.n1[b]
        if self.n2[a, b]:
            p += 0.60 * self.n3[a, b, c] / self.n2[a, b]
        return math.log(p)

    def compose(self, gloss, beam: int = 12) -> list[str]:
        hyps = [(0.0, ("<s>", "<s>"))]

        def fillers(hs):
            out = []
            for s, h in hs:
                for w in self.fill:
                    if self.n2[h[-1], w] >= 3 and w != h[-1]:
                        out.append((s + self.lp(h[-2], h[-1], w) + self.word_bonus, h + (w,)))
            return sorted(out, reverse=True)[:beam]

        for g in gloss:
            one = fillers(hyps)
            nxt = []
            forms = self.forms.get(g) or [(g.lower(), 0.0)]
            for s, h in hyps + one + fillers(one):
                nxt += [(s + self.lp(h[-2], h[-1], w) + f + self.word_bonus, h + (w,)) for w, f in forms]
            hyps = sorted(nxt, reverse=True)[:beam]
        best = max(hyps, key=lambda x: x[0] + self.lp(x[1][-2], x[1][-1], "</s>"))
        return list(best[1][2:])


def score(comp: Composer, items: list) -> dict:
    """items: (gloss, reference words). 'literal' = the glosses in lower case, i.e. no stage 2 at all."""
    refs = [list(r) for _, r in items]
    hyps, lit = [comp.compose(g) for g, _ in items], [[x.lower() for x in g] for g, _ in items]
    return {"n": len(items), "wer_literal": ctc.wer(refs, lit), "wer_compose": ctc.wer(refs, hyps),
            "exact_literal": sum(r == h for r, h in zip(refs, lit)) / len(refs),
            "exact_compose": sum(r == h for r, h in zip(refs, hyps)) / len(refs), "outputs": hyps}


def uece_items(root: Path) -> list:
    return [(to_gloss(w), w) for w in sorted({e.words for e in load_annotations(root)}) if len(w) > 1]


def build(path: Path = PAIRS, exclude: set | None = None) -> tuple[Composer, dict]:
    """The model from the training pairs; ``word_bonus`` (sentence length) is chosen on UFPB dev pairs only."""
    if not path.exists():
        raise SystemExit(f"{path} not found: see continuous/ufpb.py, then run `python -m continuous.ufpb prepare`")
    data = load(path)
    comp = Composer([p for p in data["train"] if not exclude or p[1] not in exclude])
    dev, best = data["dev"][:300], None
    for b in (-2.0, -1.5, -1.0, -0.5, 0.0):
        comp.word_bonus = b
        w = score(comp, dev)["wer_compose"]
        if best is None or w < best[0]:
            best = (w, b)
    comp.word_bonus = best[1]
    return comp, data


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["prepare", "check-table", "evaluate"])
    ap.add_argument("--root", type=Path, default=UECE, help="UECE folder with annotations/")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.command == "prepare":
        print(prepare())
        return 0
    t = time.time()
    uece = uece_items(args.root)
    comp, data = build(exclude={w for _, w in uece})
    print(f"{len(data['train'])} training pairs, word bonus {comp.word_bonus}, {time.time() - t:.0f} s", flush=True)
    if args.command == "check-table":
        for w, g in GLOSS.items():
            n = comp.total[w]
            top = comp.by_word[w].most_common(2)
            signed = comp.kept[w] / n if n else 0
            differs = n >= 20 and ((signed > 0.5) != bool(g) or (g and signed > 0.5 and top[0][0] != g))
            if differs:
                print(f"{w:14s} ours {g or '(dropped)':14s} UFPB: signed {signed:4.0%} of {n:5d}, "
                      + ", ".join(f"{a} {k}" for a, k in top))
        return 0
    for name, items in (("UFPB test (500)", data["test"][:500]), ("UECE sentences", uece)):
        r = score(comp, items)
        print(f"{name}: n {r['n']}  WER literal {r['wer_literal']:.1%} -> compose {r['wer_compose']:.1%}   "
              f"exact {r['exact_literal']:.1%} -> {r['exact_compose']:.1%}")
        for (g, ref), h in list(zip(items, r["outputs"]))[:: max(1, len(items) // 14)][:14]:
            print(f"   {' '.join(g)}  |  {' '.join(ref)}  ->  {' '.join(h)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
