"""Export frames for web/check.html, decoded exactly as modern/landmarks.py decodes them (cv2, INTER_AREA, 1280x720).

    python scripts/export_check_frames.py minds__s01__aluno__01 minds__s06__cinco__03

Writes data/cache/web_check/<key>/NNNN.png (lossless; ~1.2 MB per frame, delete when done).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2  # noqa: E402

from common.dataset import CACHE, VIDEOS  # noqa: E402
from modern.landmarks import PROC_H, PROC_W  # noqa: E402

DEFAULT = ["minds__s01__aluno__01", "minds__s06__cinco__03", "minds__s08__banheiro__02"]


def main(keys):
    for key in keys:
        source, signer, sign, take = key.split("__")
        out = CACHE / "web_check" / key
        out.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(VIDEOS / source / signer / sign / f"{take}.mp4"))
        n = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(out / f"{n:04d}.png"), frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            n += 1
        (out / "n.txt").write_text(str(n))
        print(key, n, "frames")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
