"""Synthetic smoke test: writes a tiny fake dataset in the exact LIBRAS-EQT-UECE layout and runs the whole pipeline.

    python -m continuous.synthetic            # CPU, about a minute; exits non-zero if something is wrong
    python -m continuous.synthetic --device cuda

It checks the parts that can break on a new machine before the real run: the pickled annotations (allow-listed
unpickler), folder-name matching (including a mojibake folder and hand-only files), extracted folder vs zip,
features, CTC training with the chosen device / mixed precision, greedy and beam decoding, WER and the JSON output.
No real data is used or needed.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np

WORDS = ["eu", "quero", "luz", "energia", "pagar", "conta", "sim", "não"]
SENTENCES = ["Eu quero luz.", "Eu quero pagar conta.", "Sim, eu quero.", "Não quero.", "Quero energia.",
             "Eu quero energia.", "Pagar conta.", "Sim, pagar.", "Não, eu quero luz.", "Luz energia.",
             "Conta, sim.", "Eu não quero pagar."]


def _word_path(w: int, n: int, rng) -> np.ndarray:
    """Right-wrist path for word w: a straight stroke in direction w * 45 deg plus a word-specific curl."""
    t = np.linspace(0, 1, n)[:, None]
    ang = np.deg2rad(45 * w)
    d = np.array([np.cos(ang), np.sin(ang)]) * 0.12
    curl = 0.03 * np.sin(2 * np.pi * t * (1 + w % 3)) * np.array([[-np.sin(ang), np.cos(ang)]])
    return np.array([0.55, 0.55]) + t * d + curl + rng.normal(0, 0.003, (n, 2))


def _recording(words: list[int], signer: int, rng) -> tuple[np.ndarray, np.ndarray]:
    path = []
    for w in words:
        seg = _word_path(w, int(rng.integers(10, 16)), rng)
        if path:
            a = path[-1][-1]
            path.append(np.linspace(a, seg[0], int(rng.integers(3, 6)) + 2)[1:-1])
        path.append(seg)
    wrist = np.concatenate(path)
    off = np.array([0.03 * (signer - 3), 0.02 * (signer % 2)])
    scale = 1 + 0.05 * (signer - 3)
    wrist = (wrist - 0.5) * scale + 0.5 + off
    T = len(wrist)
    finger = np.random.default_rng(signer).normal(0, 0.03, (21, 2))
    full = np.zeros((T, 318), np.float32)
    face = np.array([0.5, 0.3]) + off + np.random.default_rng(7).normal(0, 0.03, (56, 2))
    full[:, :168] = np.concatenate([face, np.zeros((56, 1))], 1).ravel()[None] + rng.normal(0, 0.002, (T, 168))
    sh_l, sh_r = np.array([0.62, 0.5]) + off, np.array([0.38, 0.5]) + off
    pose = [sh_l, sh_r, sh_l + [0.02, 0.2], sh_r + [-0.02, 0.2]]
    for k, p in enumerate(pose):
        full[:, 168 + 4 * k:168 + 4 * k + 4] = [*p, 0.0, 0.99]
    full[:, 168 + 16:168 + 20] = np.c_[sh_l + [0.0, 0.3] + np.zeros((T, 2)), np.zeros(T), np.full(T, 0.9)]
    full[:, 168 + 20:168 + 24] = np.c_[wrist, np.zeros(T), np.full(T, 0.99)]
    hand = np.zeros((T, 21, 3), np.float32)
    hand[:, :, :2] = wrist[:, None] + finger[None] * scale
    full[:, 192 + 63:] = hand.reshape(T, 63)                          # slot 1 = right hand; slot 0 absent
    return full, full[:, 192:].copy()


def make_dataset(root: Path, seed: int = 0, takes: int = 2) -> Path:
    rng = np.random.default_rng(seed)
    labels = [w.capitalize() + "." for w in WORDS] + SENTENCES
    lm = root / "Landmarks"
    parts = {"train": {"prefix": "Libras-EQT-UECE"}, "dev": {"prefix": "Libras-EQT-UECE"},
             "test": {"prefix": "Libras-EQT-UECE"}}
    img = 1000
    for n, label in enumerate(labels, 1):
        words = [WORDS.index(w.strip(".,").lower()) for w in label.split()]
        folder = f"{n}_{label.rstrip('.')}"
        if "Não" in folder:                                            # a zip tool that mangled the accents
            folder = folder.replace("ã", "ã".encode("utf-8").decode("latin-1"))
        for signer in range(1, 6):
            for _ in range(takes):
                img += 1
                full, hand = _recording(words, signer, rng)
                for tree, arr in (("Landmarks", full), ("Hand Landmarks", hand)):
                    if tree == "Landmarks" and img % 37 == 0:
                        continue                                       # some recordings only in the hand tree
                    d = lm / f"Libras-EQT-UECE ({tree})" / folder / f"INFORMANTE {signer}"
                    d.mkdir(parents=True, exist_ok=True)
                    np.save(d / f"IMG_{img}.npy", arr)
                fid = f"{label.replace(' ', '_')}_INFORMANTE {signer}_IMG_{img}"
                toks = [t for w in label.split() for t in (w, " ")][:-1]
                p = rng.choice(["train", "dev", "test"], p=[0.6, 0.2, 0.2])
                parts[p][fid] = {"fileid": fid, "signer": f"INFORMANTE {signer}",
                                 "original_info": [{"label_gloss": [], "label_char": toks}]}
    ann = root / "annotations"
    ann.mkdir(parents=True, exist_ok=True)
    for p, d in parts.items():                                         # same pickled 0-d object array as the release
        np.save(ann / f"{p}.npy", np.array(d, dtype=object), allow_pickle=True)
    return lm


def _unit_checks():
    from continuous import ctc
    from continuous.uece import ascii_key, clean_word
    assert ctc.wer([["a", "b", "c"]], [["a", "c"]]) == 1 / 3
    assert ctc.edit_distance("kitten", "sitting") == 3
    lp = np.log(np.full((6, 4), 0.01))
    for t, c in enumerate([1, 1, 0, 1, 2, 0]):
        lp[t, c] = np.log(0.97)
    assert ctc.greedy(lp) == [1, 1, 2], ctc.greedy(lp)
    assert ctc.beam(lp, 5) == [1, 1, 2], ctc.beam(lp, 5)
    assert ascii_key("Não, eu") == ascii_key("NÃ£o eu") == ascii_key("N�o eu") == "noeu"
    assert clean_word("Oi,") == "oi" and clean_word("sobre…") == "sobre" and clean_word("e-mail.") == "e-mail"
    from continuous import avatars as av
    rng = np.random.default_rng(0)
    y = 2.6 - 2.4 * np.sin(np.linspace(0, np.pi, 60)) ** 2                  # one hand goes up and comes down
    sign = np.zeros((60, av.FEAT_DIM + 112), np.float32)
    sign[:, 2:10] = (-0.5, 0, 0.5, 0, -0.7, 1.3, 0.7, 1.3)
    sign[:, 10:14] = np.c_[np.full(60, -0.8), np.full(60, 2.6), np.full(60, 0.8), y]
    sign[:, av.O + 63:av.O + 126] = np.tile(np.c_[np.full(60, 0.8), y, np.zeros(60)], 21)
    sign[:, av.FEAT_DIM - 1] = 1
    same = av.vary(sign, av.Avatar())
    assert np.allclose(same, sign, atol=1e-5)                              # the neutral avatar changes nothing
    s, joins = av.compose([sign, sign, sign], av.Avatar.random(rng), rng)
    assert s.shape[1] == sign.shape[1] and np.isfinite(s).all() and len(joins) == 2
    assert set(np.unique(s[:, av.FEAT_DIM - 2:av.FEAT_DIM])) <= {0.0, 1.0}
    assert (s[joins[0][0]:joins[1][1], 13] < av.REST_Y).all()              # no rest between signs
    from continuous import ufpb
    assert ufpb.norm_gloss("EU NÃO_TER DOCUMENTO&PAPEL 1S_PEDIR_2S E-MAIL [PONTO]") == (
        "EU", "NÃO", "TER", "DOCUMENTO", "PEDIR", "EMAIL")
    toy = [(("EU", "QUERER", x.upper()), ("eu", "quero", "a", x)) for x in ("luz", "conta", "casa", "rua")] * 5
    toy += [(("PAGAR", "CONTA"), ("pagar", "a", "conta")), (("VER", "LUZ"), ("ver", "a", "luz"))] * 5
    c = ufpb.Composer(toy)
    assert c.compose(("EU", "QUERER", "LUZ")) == ["eu", "quero", "a", "luz"], c.compose(("EU", "QUERER", "LUZ"))
    assert c.compose(("PAGAR", "LUZ")) == ["pagar", "a", "luz"], c.compose(("PAGAR", "LUZ"))   # never seen
    print("unit checks ok")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--keep", action="store_true", help="keep the temporary folder")
    args = ap.parse_args(argv)
    _unit_checks()

    from continuous.train import main as train_main
    from continuous.uece import LandmarkStore, build_corpus, load_annotations

    tmp = Path(tempfile.mkdtemp(prefix="uece_synth_"))
    try:
        lm = make_dataset(tmp)
        n_ann = len(load_annotations(tmp))
        store = LandmarkStore(lm)
        hits = [store.find(e) for e in load_annotations(tmp)]
        assert all(hits), f"{sum(h is None for h in hits)} synthetic recordings not matched"
        assert any("full" not in h for h in hits), "hand-only fallback not exercised"

        res = train_main(["--root", str(tmp), "--splits", "official,unseen,signer-1", "--epochs", str(args.epochs),
                          "--eval-every", "5", "--patience", "100", "--dim", "64", "--hidden", "64",
                          "--layers", "1", "--batch-size", "16", "--beam", "5", "--no-fetch", "--threads", "2",
                          "--device", args.device, "--out", str(tmp / "results.json")])
        off = res["splits"]["official"]
        hist = off["history"]
        assert hist[-1]["loss"] < hist[0]["loss"], "training loss did not go down"
        assert off["test"]["wer_greedy"] < 0.5, f"official WER {off['test']['wer_greedy']:.1%} on easy synthetic data"
        assert "wer_beam" in off["test"] and "phrase_list_acc" in off["test"]

        # Second round: pseudo-gloss targets, local (conv) context, concatenation, time masking, an unseen fold,
        # tagged output; then diagnostics from the saved checkpoints and stage 2 on perfect glosses.
        r2 = train_main(["--root", str(tmp), "--splits", "official,unseen-1", "--tag", "synthgloss",
                         "--target", "gloss", "--context", "conv", "--concat-prob", "0.5", "--time-mask", "0.5",
                         "--epochs", str(args.epochs), "--eval-every", "5", "--patience", "100", "--dim", "64",
                         "--layers", "1", "--batch-size", "16", "--beam", "5", "--no-fetch", "--threads", "2",
                         "--device", args.device, "--out", str(tmp / "r2" / "synthgloss.json")])
        g = r2["splits"]["official"]["test"]
        assert g["wer_greedy"] < 0.5, f"gloss/conv official WER {g['wer_greedy']:.1%}"
        assert (tmp / "r2" / "synthgloss" / "unseen-1.predictions.jsonl").exists()
        assert (tmp / "runs" / "synthgloss" / "official.pt").exists()
        from continuous import diagnose, stage2
        diagnose.main(["--from-checkpoints", str(tmp / "runs" / "synthgloss"), "--tag", "rediag",
                       "--root", str(tmp), "--out-dir", str(tmp / "r2"), "--device", args.device, "--hands"])
        diag = json.loads((tmp / "r2" / "rediag_diagnostics.json").read_text(encoding="utf-8"))
        assert abs(diag["splits"]["official"]["wer"] - g["wer_greedy"]) < 1e-6, "re-evaluation differs"
        stage2.main(["--oracle", "--backend", "intent", "--root", str(tmp), "--out-dir", str(tmp / "r2")])
        stage2.main([str(tmp / "r2" / "synthgloss" / "official.predictions.jsonl"), "--backend", "intent",
                     "--root", str(tmp), "--out-dir", str(tmp / "r2")])
        s2 = json.loads((tmp / "r2" / "official_intent.json").read_text(encoding="utf-8"))["metrics"]
        assert s2["intent_accuracy"] > 0.5, s2

        # The same data read straight from a zip, with no feature cache.
        zpath = tmp / "Landmarks.zip"
        with zipfile.ZipFile(zpath, "w") as z:
            for f in lm.rglob("*.npy"):
                z.write(f, "Landmarks/" + str(f.relative_to(lm)).replace("\\", "/"))
        shutil.rmtree(lm)
        c2 = build_corpus(tmp, cache=False, fetch=False)
        assert len(c2.entries) == n_ann, (len(c2.entries), n_ann)
        print(f"\nSMOKE TEST PASSED: official test WER {off['test']['wer_greedy']:.1%} "
              f"(beam {off['test']['wer_beam']:.1%}); gloss + conv + concat + mask WER {g['wer_greedy']:.1%}; "
              f"diagnostics and stage 2 ok; zip loader ok, {n_ann} synthetic recordings")
        return 0
    finally:
        if args.keep:
            print(f"kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
