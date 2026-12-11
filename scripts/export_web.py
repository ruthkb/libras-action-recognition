"""Export what the browser demo (web/) needs: GRU weights, sign reference animations, and a golden test.

    python scripts/export_web.py

Writes web/model/:
  gru_minds.bin    float32 little-endian weights of the final modern model (data/cache/modern/gru_minds.pt)
  gru_minds.json   tensor names, shapes and offsets into the .bin, the class names and feature constants
  signs.json       one MINDS-Libras take per sign as raw landmarks (no video, no face): the "how to sign it" loops
  golden.json      normalised + resampled inputs and the PyTorch logits for a few clips, to test web/gru.js
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from common.dataset import CACHE, REPO, index, labels  # noqa: E402
from modern.landmarks import FEAT_DIM, POSE_IDX, normalise  # noqa: E402
from modern.train_eval import LM_DIR, T, SignGRU, resample  # noqa: E402

OUT = REPO / "web" / "model"
REFERENCE_SIGNER, REFERENCE_TAKE = "s05", "01"   # one take per sign for the reference loop


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ck = torch.load(CACHE / "modern" / "gru_minds.pt")
    classes = ck["classes"]
    model = SignGRU(len(classes))
    model.load_state_dict(ck["state"])
    model.eval()

    tensors, blobs, offset = [], [], 0
    for name, t in ck["state"].items():
        a = t.detach().cpu().numpy().astype("<f4")
        tensors.append({"name": name, "shape": list(a.shape), "offset": offset, "length": int(a.size)})
        blobs.append(a.ravel())
        offset += a.size
    np.concatenate(blobs).tofile(OUT / "gru_minds.bin")
    (OUT / "gru_minds.json").write_text(json.dumps({
        "classes": classes, "T": T, "feat_dim": FEAT_DIM, "pose_idx": POSE_IDX, "hidden": 128,
        "tensors": tensors, "source": "modern/train_eval.py final model, trained on all 250 MINDS-Libras clips",
    }, indent=1))

    samples = index("minds")
    signs = {}
    for s in samples:
        if s.signer == REFERENCE_SIGNER and s.take == REFERENCE_TAKE:
            raw = np.load(LM_DIR / f"{s.key}.npy")[::2]          # 15 fps is enough for a loop
            signs[s.sign] = np.round(raw, 3).tolist()
    (OUT / "signs.json").write_text(json.dumps({
        "fps": 15, "pose_idx": POSE_IDX,
        "note": f"MINDS-Libras (CC BY 4.0, Rezende et al. 2021), signer {REFERENCE_SIGNER}, take {REFERENCE_TAKE}: "
                "MediaPipe landmarks only, no video",
        "signs": signs}, separators=(",", ":")))

    golden = []
    for s in samples[::25]:
        x = resample(normalise(np.load(LM_DIR / f"{s.key}.npy"))).astype(np.float32)
        with torch.no_grad():
            logits = model(torch.tensor(x[None]))[0].numpy()
        golden.append({"key": s.key, "sign": s.sign, "x": np.round(x, 6).tolist(), "logits": logits.tolist()})
    (OUT / "golden.json").write_text(json.dumps(golden, separators=(",", ":")))

    for p in sorted(OUT.iterdir()):
        print(f"{p.name}: {p.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
