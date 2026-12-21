"""Stage 2: from recognised (pseudo-)glosses to a meaning or a Portuguese sentence.

Stage 1 (continuous.train --target gloss) writes signs, not Portuguese: "EU QUERER PAGAR PIX". Stage 2 turns that
into something a person reads. Four backends:

* ``intent``: the nearest known label (most shared signs, order ignored; then edit distance) and its meaning (continuous/gloss.py). Free,
  offline, closed-domain: the output can only be one of the known sentences or meanings.
* ``llm``: a language model writes the sentence, from a short instruction and a few example pairs. Any
  OpenAI-compatible chat API works: a paid one (set OPENAI_API_KEY) or a free local model, for instance Ollama
  (``--base-url http://localhost:11434/v1 --model <name>``, no key).
* ``compose``: writes the sentence from word counts over the UFPB text corpora (continuous/ufpb.py). Free, offline
  and open-vocabulary, but plainer Portuguese than a language model. Needs data/ufpb_gloss/pairs.jsonl.
* ``literal``: the glosses in lower case, i.e. no stage 2. The baseline the others have to beat.

Inputs:

* ``--oracle``: the dataset's own labels turned into perfect pseudo-glosses. Measures stage 2 alone, with no
  recognition errors. Needs only the annotation files (61 KB), no landmarks and no GPU.
* a ``*.predictions.jsonl`` from continuous.train or continuous.diagnose: stage 2 on real stage-1 output.
  Word-target predictions are converted to pseudo-glosses first, so stage 2 also applies to the first round.

    python -m continuous.stage2 --oracle --backend intent
    python -m continuous.stage2 --oracle --backend llm --model <model>                     # OPENAI_API_KEY set
    python -m continuous.stage2 --oracle --backend llm --base-url http://localhost:11434/v1 --model <local model>
    python -m continuous.stage2 results/continuous/gloss/unseen-0.predictions.jsonl --backend intent

Writes results/continuous/stage2/<input>_<backend>.json (metrics and examples) and a .stage2.jsonl with every output
(git-ignored). LLM answers are cached in data/stage2_cache.jsonl, so a rerun costs nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from common.dataset import DATA, RESULTS
from continuous import ctc
from continuous.gloss import GLOSS, intent_of, nearest, to_gloss
from continuous.uece import UECE, clean_word, load_annotations

CACHE = DATA / "stage2_cache.jsonl"

SYSTEM_PT = (
    "Você recebe uma sequência de glosas de Libras reconhecidas automaticamente em um vídeo, possivelmente com erros. "
    "As glosas são sinais escritos em maiúsculas, sem artigos nem preposições, com verbos no infinitivo e números em "
    "algarismos. O contexto é o atendimento ao cliente de uma companhia de energia elétrica (luz, faturas, pagamento, "
    "vencimento, religação). Escreva a frase que a pessoa quis dizer em {language}, curta e natural, como ela "
    "falaria. Responda somente com a frase, sem aspas e sem explicações."
)


def words_of(text: str) -> list[str]:
    return [w for w in (clean_word(t) for t in text.replace(",", " ").split()) if w]


# ----------------------------------------------------------------------------------------------- inputs

def oracle_items(root: Path) -> list[dict]:
    labels = sorted({e.words for e in load_annotations(root)})
    return [{"gloss": " ".join(to_gloss(w)), "label": " ".join(w), "intent": intent_of(w)} for w in labels]


def prediction_items(path: Path) -> list[dict]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        hyp = p["greedy"].split()
        if hyp and all(w in GLOSS for w in hyp):           # Portuguese-word predictions -> pseudo-glosses
            hyp = list(to_gloss(hyp))
        items.append({"gloss": " ".join(hyp), "label": p["label"], "intent": p["intent"], "signer": p["signer"]})
    return items


# ----------------------------------------------------------------------------------------------- backends

def intent_backend(items: list[dict], menu: list[tuple], leave_one_out: bool) -> list[str]:
    """menu: (gloss tokens, Portuguese label). Returns the Portuguese label nearest to each item's glosses."""
    out = []
    for it in items:
        g = it["gloss"].split()
        cands = [m for m in menu if not (leave_one_out and m[1] == it["label"])]
        out.append(cands[nearest(g, [m[0] for m in cands])][1])
    return out


def _load_cache() -> dict:
    if not CACHE.exists():
        return {}
    return {d["key"]: d["text"] for d in map(json.loads, CACHE.read_text(encoding="utf-8").splitlines()) if d}


def chat(base_url: str, model: str, messages: list[dict], api_key: str | None, timeout: float = 120) -> str:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0}).encode("utf-8")
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {api_key}"} if api_key else {})})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(5 * (attempt + 1))
                continue
            raise SystemExit(f"LLM API error {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    raise SystemExit("LLM API kept failing")


def llm_backend(items: list[dict], examples: list[dict], args) -> list[str]:
    system = SYSTEM_PT.format(language=args.language)
    shots = []
    for ex in examples:
        shots += [{"role": "user", "content": ex["gloss"]}, {"role": "assistant", "content": ex["sentence"]}]
    cache, out, asked = _load_cache(), [], 0
    key_env = os.environ.get("STAGE2_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if "api.openai.com" in args.base_url and not key_env:
        raise SystemExit("set OPENAI_API_KEY, or use --base-url for a local model (e.g. Ollama)")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with open(CACHE, "a", encoding="utf-8") as cf:
        for it in items:
            messages = [{"role": "system", "content": system}, *shots, {"role": "user", "content": it["gloss"] or "-"}]
            key = hashlib.sha256(json.dumps([args.base_url, args.model, messages], ensure_ascii=False)
                                 .encode("utf-8")).hexdigest()
            if key not in cache:
                cache[key] = chat(args.base_url, args.model, messages, key_env)
                cf.write(json.dumps({"key": key, "text": cache[key]}, ensure_ascii=False) + "\n")
                cf.flush()
                asked += 1
            out.append(cache[key])
    print(f"  {asked} new LLM calls, {len(items) - asked} from cache", flush=True)
    return out


# ----------------------------------------------------------------------------------------------- metrics

def score(items: list[dict], outputs: list[str]) -> dict:
    refs = [it["label"].split() for it in items]
    hyps = [words_of(o) for o in outputs]
    content = lambda s: [w for w in s if GLOSS.get(w, w) != ""]
    return {
        "n": len(items),
        "exact_sentence": sum(r == h for r, h in zip(refs, hyps)) / max(len(items), 1),
        "wer": ctc.wer(refs, hyps),
        "wer_content_words": ctc.wer([content(r) for r in refs], [content(h) for h in hyps]),
        "intent_accuracy": sum(intent_of(h) == it["intent"] for it, h in zip(items, hyps)) / max(len(items), 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="?", type=Path, help="a *.predictions.jsonl from stage 1")
    ap.add_argument("--oracle", action="store_true", help="perfect pseudo-glosses from the labels instead")
    ap.add_argument("--backend", choices=["intent", "llm", "compose", "literal"], default="intent")
    ap.add_argument("--root", type=Path, default=UECE, help="dataset folder with annotations/")
    ap.add_argument("--leave-one-out", action="store_true",
                    help="intent: leave the item's own sentence out of the menu (with --oracle this is the default; "
                         "otherwise the exact sentence is trivially found)")
    ap.add_argument("--model", help="llm: model name")
    ap.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                    help="llm: OpenAI-compatible API (default OPENAI_BASE_URL or OpenAI); Ollama: "
                         "http://localhost:11434/v1")
    ap.add_argument("--language", default="português do Brasil",
                    help="llm: output language (metrics only make sense for Portuguese)")
    ap.add_argument("--shots", type=int, default=12, help="llm: example pairs in the prompt (never scored)")
    ap.add_argument("--limit", type=int, default=0, help="score at most this many items (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=RESULTS / "continuous" / "stage2")
    args = ap.parse_args(argv)
    if not args.oracle and not args.predictions:
        ap.error("give a predictions file or --oracle")
    if args.backend == "llm" and not args.model:
        ap.error("--model is required for the llm backend")

    all_labels = sorted({e.words for e in load_annotations(args.root)})
    menu = [(to_gloss(w), " ".join(w)) for w in all_labels]
    items = oracle_items(args.root) if args.oracle else prediction_items(args.predictions)
    name = "oracle" if args.oracle else args.predictions.name.replace(".predictions.jsonl", "")

    rng = random.Random(args.seed)
    examples = []
    if args.backend == "llm":
        scored_labels = {it["label"] for it in items}
        pool = [m for m in menu if m[1] not in scored_labels] if not args.oracle else list(menu)
        rng.shuffle(pool)
        multi = [m for m in pool if len(m[1].split()) > 2]
        examples = [{"gloss": " ".join(g), "sentence": s} for g, s in multi[:args.shots]]
        shot_labels = {e["sentence"] for e in examples}
        items = [it for it in items if it["label"] not in shot_labels]       # never score an example
    if args.limit:
        rng.shuffle(items)
        items = items[:args.limit]

    t = time.time()
    if args.backend == "intent":
        outputs = intent_backend(items, menu, leave_one_out=args.leave_one_out or args.oracle)
    elif args.backend == "literal":
        outputs = [it["gloss"].lower() for it in items]
    elif args.backend == "compose":
        from continuous import ufpb
        comp, _ = ufpb.build(exclude=set(all_labels))              # no dataset sentence among the training pairs
        outputs = [" ".join(comp.compose(it["gloss"].split())) for it in items]
    else:
        outputs = llm_backend(items, examples, args)
    metrics = score(items, outputs)
    metrics["seconds"] = round(time.time() - t, 1)
    multi = [k for k, it in enumerate(items) if len(it["label"].split()) > 1]
    if multi:
        metrics["multiword"] = score([items[k] for k in multi], [outputs[k] for k in multi])

    base = f"{name}_{args.backend}" + (f"_{re.sub(r'[^A-Za-z0-9-]', '-', args.model)}" if args.model else "")
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path, items_path = out_dir / f"{base}.json", out_dir / f"{base}.stage2.jsonl"
    summary = {"input": name, "backend": args.backend, "model": args.model,
               "base_url": args.base_url if args.backend == "llm" else None, "language": args.language,
               "leave_one_out": args.leave_one_out or (args.oracle and args.backend == "intent"),
               "shots": [e["sentence"] for e in examples], "metrics": metrics,
               "examples": [{"gloss": it["gloss"], "ref": it["label"], "out": o}
                            for it, o in list(zip(items, outputs))[:: max(1, len(items) // 25)][:25]]}
    json_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8")
    with open(items_path, "w", encoding="utf-8") as f:
        for it, o in zip(items, outputs):
            f.write(json.dumps({**it, "out": o}, ensure_ascii=False) + "\n")
    m = metrics
    print(f"{name} / {args.backend}: {m['n']} items, exact sentence {m['exact_sentence']:.1%}, WER {m['wer']:.1%}, "
          f"content-word WER {m['wer_content_words']:.1%}, intent {m['intent_accuracy']:.1%}")
    print(f"saved {json_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
