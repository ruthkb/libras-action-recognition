"""Record your own LIBRAS samples with a webcam, in the layout both pipelines read.

    python scripts/record_webcam.py --signer ruth --words saudade familia feliz domingo oi --takes 5

Each take: a 3-second countdown, then ~2 s standing still with your hands down (the 2015 pipeline learns the
background from the first 50 frames), then the sign, then SPACE to stop. ESC skips a take; Q quits.
Files go to data/videos/own/<signer>/<word>/<take>.mp4, which is git-ignored and never committed.
Train on them with:  python -m original.train_eval --source own  /  python -m modern.train_eval --source own
(5-fold by signer needs 5 signers; with fewer, use the 'random' protocol numbers.)
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.dataset import VIDEOS  # noqa: E402

W, H, FPS = 1280, 720, 30


def overlay(frame, text, colour=(255, 255, 255)):
    cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(frame, text, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, colour, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--signer", required=True, help="an id, e.g. your first name or s01")
    ap.add_argument("--words", nargs="+", required=True)
    ap.add_argument("--takes", type=int, default=5)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    for word in args.words:
        for take in range(1, args.takes + 1):
            dest = VIDEOS / "own" / args.signer / word / f"{take:02d}.mp4"
            dest.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            while time.time() - t0 < 3:  # countdown, not recorded
                ok, frame = cap.read()
                frame = cv2.resize(frame, (W, H))
                overlay(frame, f"'{word}' take {take}/{args.takes}  starts in {3 - int(time.time() - t0)}")
                cv2.imshow("record", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return
            vw = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
            t0, skipped = time.time(), False
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.resize(frame, (W, H))
                vw.write(frame)
                view = frame.copy()
                still = time.time() - t0 < 2
                overlay(view, "stay still..." if still else f"sign '{word}' - SPACE to stop",
                        (0, 200, 255) if still else (0, 255, 0))
                cv2.imshow("record", view)
                k = cv2.waitKey(1) & 0xFF
                if k == 32:
                    break
                if k == 27:
                    skipped = True
                    break
                if k == ord("q"):
                    vw.release()
                    dest.unlink(missing_ok=True)
                    return
            vw.release()
            if skipped:
                dest.unlink(missing_ok=True)
            else:
                print(f"saved {dest}")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
