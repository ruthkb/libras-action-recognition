"""CTC decoding (greedy, prefix beam search, phrase list) and word error rate."""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

BLANK = 0


def greedy(logp: np.ndarray) -> list[int]:
    """logp: (T, V) log-probabilities. Best path, repeats collapsed, blanks removed."""
    best = logp.argmax(axis=1)
    out, prev = [], BLANK
    for t in best:
        if t != prev and t != BLANK:
            out.append(int(t))
        prev = t
    return out


def _lse(*xs):
    m = max(xs)
    return m if m == -math.inf else m + math.log(sum(math.exp(x - m) for x in xs))


def beam(logp: np.ndarray, width: int = 10, prune: int = 10) -> list[int]:
    """CTC prefix beam search without a language model. At each frame only the `prune` most likely tokens are
    expanded, which keeps it fast in pure Python (T x width x prune)."""
    beams = {(): (0.0, -math.inf)}                   # prefix -> (log p ending in blank, log p ending in non-blank)
    for t in range(len(logp)):
        row = logp[t]
        cand = np.argpartition(-row, min(prune, len(row) - 1))[:prune]
        nxt = defaultdict(lambda: (-math.inf, -math.inf))
        for prefix, (pb, pnb) in beams.items():
            b, nb = nxt[prefix]
            nxt[prefix] = (_lse(b, pb + row[BLANK], pnb + row[BLANK]), nb)
            last = prefix[-1] if prefix else None
            for c in cand:
                c = int(c)
                if c == BLANK:
                    continue
                p = row[c]
                ext = prefix + (c,)
                b2, nb2 = nxt[ext]
                if c == last:
                    nxt[ext] = (b2, _lse(nb2, pb + p))                 # a repeat needs a blank in between
                    b, nb = nxt[prefix]
                    nxt[prefix] = (b, _lse(nb, pnb + p))               # or it is the same token held longer
                else:
                    nxt[ext] = (b2, _lse(nb2, pb + p, pnb + p))
        beams = dict(sorted(nxt.items(), key=lambda kv: -_lse(*kv[1]))[:width])
    return list(max(beams.items(), key=lambda kv: _lse(*kv[1]))[0])


@torch.no_grad()
def phrase_list(logp: torch.Tensor, phrases: list[list[int]]) -> int:
    """Index of the phrase with the highest CTC likelihood, for an application that knows its phrase list.
    logp: (T, V) log-probabilities (any device)."""
    T = logp.shape[0]
    n = len(phrases)
    targets = torch.tensor([t for p in phrases for t in p], dtype=torch.long, device=logp.device)
    tl = torch.tensor([len(p) for p in phrases], dtype=torch.long)
    lp = logp.float().unsqueeze(1).expand(T, n, logp.shape[1]).contiguous()
    nll = F.ctc_loss(lp, targets, torch.full((n,), T, dtype=torch.long), tl, blank=BLANK,
                     reduction="none", zero_infinity=False)
    return int(nll.argmin())


def edit_distance(ref, hyp) -> int:
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1]


def wer(refs, hyps) -> float:
    """Corpus word error rate: total edits / total reference words."""
    n = sum(len(r) for r in refs)
    return sum(edit_distance(r, h) for r, h in zip(refs, hyps)) / max(n, 1)
