"""Translate one sign: video file or webcam in, annotated video out (hand trajectory + word in Portuguese).

This is the output the 2015 prototype produced. Train first (python -m original.train_eval / python -m modern.train_eval).

    python translate.py data/videos/minds/s01/aluno/01.mp4 --pipeline original
    python translate.py data/videos/minds/s01/aluno/01.mp4 --pipeline modern --out out.mp4
    python translate.py 0 --pipeline modern        # webcam: SPACE starts/stops a sign, ESC quits
"""
from __future__ import annotations

import argparse
import time

import cv2
import numpy as np

from common.dataset import CACHE

W, H = 1280, 720


class Original:
    def __init__(self, source):
        import joblib
        from original.pipeline import Pipeline2015
        bundle = joblib.load(CACHE / "original" / f"svm_{source}.joblib")
        self.model, self.classes, self.Pipe = bundle["model"], bundle["classes"], Pipeline2015
        self.reset()

    def reset(self):
        self.pipe = self.Pipe()

    def step(self, frame):
        self.pipe.step(frame)

    def classify(self) -> str:
        from original.train_eval import hog_features
        return self.classes[int(self.model.predict(hog_features(self.pipe.trajectory_image())[None])[0])]

    def draw(self, frame, word):
        return self.pipe.annotate(frame, word)


class Modern:
    def __init__(self, source):
        import torch
        from modern.landmarks import Extractor, normalise
        from modern.train_eval import SignGRU, resample
        ck = torch.load(CACHE / "modern" / f"gru_{source}.pt")
        self.classes = ck["classes"]
        self.model = SignGRU(len(self.classes))
        self.model.load_state_dict(ck["state"])
        self.model.eval()
        self.ex, self.normalise, self.resample, self.torch = Extractor(), normalise, resample, torch
        self.reset()

    def reset(self):
        self.feats, self.tracks = [], {0: [], 1: []}

    def step(self, frame):
        f, hands, _ = self.ex(frame)
        self.feats.append(f)
        seen = set()
        for lms, hd in zip(hands.hand_landmarks, hands.handedness):
            slot = 0 if hd[0].category_name == "Left" else 1
            self.tracks[slot].append((int(lms[0].x * frame.shape[1]), int(lms[0].y * frame.shape[0])))
            seen.add(slot)
        for slot in {0, 1} - seen:
            self.tracks[slot].append(None)

    def classify(self) -> str:
        x = self.resample(self.normalise(np.stack(self.feats)))[None].astype(np.float32)
        with self.torch.no_grad():
            return self.classes[int(self.model(self.torch.tensor(x)).argmax(1))]

    def draw(self, frame, word):
        from original.pipeline import draw_polyline
        out = frame.copy()
        for slot, colour in ((0, (0, 255, 0)), (1, (255, 0, 0))):
            draw_polyline(out, self.tracks[slot][-200:], colour, 3)
        if word:
            cv2.putText(out, word, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(out, word, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 3, cv2.LINE_AA)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="video path, or a camera index such as 0")
    ap.add_argument("--pipeline", choices=["original", "modern"], default="modern")
    ap.add_argument("--source", default="minds", help="which trained model to load")
    ap.add_argument("--out", default=None, help="write the annotated video here (file input only)")
    args = ap.parse_args()
    clf = (Original if args.pipeline == "original" else Modern)(args.source)

    if args.input.isdigit():
        cap = cv2.VideoCapture(int(args.input))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        recording, word = False, ""
        print("Stand still for ~2 s, then SPACE to start a sign, SPACE to stop. ESC quits.")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(cv2.flip(frame, 1), (W, H))
            if recording:
                clf.step(frame)
            view = clf.draw(frame, word)
            if recording:
                cv2.circle(view, (W - 40, 40), 15, (0, 0, 255), -1)
            cv2.imshow("libras", view)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:
                break
            if k == 32:
                if recording:
                    word = clf.classify()
                    print(word)
                else:
                    clf.reset()
                    word = ""
                recording = not recording
        cap.release()
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frames = []
    t = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        clf.step(frame)
        frames.append(frame)
    word = clf.classify()
    dt = time.perf_counter() - t
    print(f"{word}  ({len(frames)} frames, {1000 * dt / max(len(frames), 1):.0f} ms/frame)")
    if args.out:
        vw = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        last = clf.draw(frames[-1], word)  # trajectory accumulated over the whole sign
        for fr in frames:
            vw.write(fr)
        for _ in range(int(fps * 2)):
            vw.write(last)
        vw.release()
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
