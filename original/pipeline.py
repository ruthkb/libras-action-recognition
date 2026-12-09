"""2015 pipeline, steps 1-5: background subtraction -> arms -> hands -> TLD tracking -> trajectory image.

REIMPLEMENTATION. This is not the recovered 2015 code. It is rebuilt in Python from the slides, the poster and a
C++ development snapshot (handtld.cpp, Nov 2015) that survived in Google Drive. Constants marked [C] come from that
snapshot. See METHOD.md for the sources and for every assumption.

Differences from 2015 that could not be avoided:
- TLD comes from OpenCV contrib (cv2.legacy.TrackerTLD), not the `motld` multi-object library (GPLv3, not vendored).
  It is one tracker per hand, as the poster describes ("um box de rastreamento para cada mão").
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

FRAME_W, FRAME_H = 1280, 720          # [C]/[D] scale every constant below refers to
BG_HISTORY, BG_VAR = 500, 16          # [C] createBackgroundSubtractorMOG2(500, 16, false)
BG_LEARN_FRAMES = 50                  # [C] learn for 50 frames, then freeze (learningRate 0)
MIN_CONTOUR_AREA = 5000               # [C]
MIN_ARM_MASS = 140_000                # [C] sum of foreground intensity inside the arm rectangle
HAND_BOX = 200                        # [C] 200x200 hand box
RIGHT_SHIFT = 0.63                    # [C] right hand: x + 0.63*w
TRAJ_LEN = 200                        # [C] Trajectory.init(200)
TRAJ_THICKNESS = 2                    # [C] cvLine(..., 2)
# Deviation for runtime only: OpenCV's legacy TLD costs ~0.7 s per hand per frame at 1280x720 (motld was much
# faster), so the tracker sees the foreground at half size. Boxes are scaled back; all other steps stay at 1280x720.
TRACK_SCALE = 0.5

LEFT, RIGHT = 0, 1
COLOURS = {LEFT: (0, 255, 0), RIGHT: (255, 0, 0)}  # [F] left green, right blue (BGR)


def _new_tld():
    return cv2.legacy.TrackerTLD_create()


@dataclass
class Hand:
    tracker: object | None = None
    box: tuple[int, int, int, int] | None = None
    points: list[tuple[int, int] | None] = field(default_factory=list)

    def add_point(self, p):
        self.points.append(p)
        if len(self.points) > TRAJ_LEN:
            self.points.pop(0)


def draw_polyline(img, points, colour, thickness=TRAJ_THICKNESS):
    """Same rule as OpenTLD's Trajectory::drawTrajectory: a lost frame (None) is skipped, not a break."""
    prev = None
    for p in points:
        if p is None:
            continue
        if prev is not None:
            cv2.line(img, prev, p, colour, thickness)
        prev = p


class Pipeline2015:
    def __init__(self, bg_learn_frames: int = BG_LEARN_FRAMES):
        self.bg = cv2.createBackgroundSubtractorMOG2(BG_HISTORY, BG_VAR, False)
        self.bg_left = bg_learn_frames
        self.hands = {LEFT: Hand(), RIGHT: Hand()}
        self.last_w = 0  # quirk [C]: the right-hand shift uses the previous box width
        self.arms: list = []

    # ---- steps 1-3 -------------------------------------------------------------------------------
    def detect_hands(self, frame) -> tuple[np.ndarray, dict[int, tuple[int, int, int, int]]]:
        if self.bg_left > 0:
            mask = self.bg.apply(frame, learningRate=-1)
            self.bg_left -= 1
        else:
            mask = self.bg.apply(frame, learningRate=0)
        fg = cv2.bitwise_and(frame, frame, mask=mask)
        grey = cv2.cvtColor(fg, cv2.COLOR_BGR2GRAY)
        grey = cv2.dilate(cv2.erode(grey, None), None)
        contours, _ = cv2.findContours(grey, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

        found, self.arms = {}, []
        for c in contours:
            if cv2.contourArea(c) < MIN_CONTOUR_AREA:
                continue
            rect = cv2.minAreaRect(c)
            pts = cv2.boxPoints(rect)
            d01 = math.dist(pts[0], pts[1])
            d03 = math.dist(pts[0], pts[3])
            side = LEFT if d01 > d03 else RIGHT          # [C] orientation of the arm rectangle
            x, y, w, h = cv2.boundingRect(pts.astype(np.int32))
            if not (x > 0 and w > 0 and y > 0 and h > 0 and x + w < frame.shape[1] and y + h < frame.shape[0]):
                continue
            mass = float(grey[y:y + h, x:x + w].sum())
            if x <= 1 or mass <= MIN_ARM_MASS:
                continue
            self.arms.append(pts.astype(np.int32))
            if side == RIGHT:
                x = int(x + self.last_w * RIGHT_SHIFT)
            self.last_w = HAND_BOX
            bx = min(max(x, 0), frame.shape[1] - HAND_BOX)
            by = min(max(y, 0), frame.shape[0] - HAND_BOX)
            found[side] = (bx, by, HAND_BOX, HAND_BOX)
        return fg, found

    # ---- steps 4-5 -------------------------------------------------------------------------------
    def step(self, frame):
        fg, found = self.detect_hands(frame)
        small = cv2.resize(fg, None, fx=TRACK_SCALE, fy=TRACK_SCALE, interpolation=cv2.INTER_AREA)
        for side, hand in self.hands.items():
            ok = False
            if hand.tracker is not None:
                ok, b = hand.tracker.update(small)     # [C] TLD runs on the foreground image
                if ok:
                    hand.box = tuple(int(v / TRACK_SCALE) for v in b)
            if not ok:
                hand.tracker, hand.box = None, None
                if side in found:                       # (re)initialise only when lost [C]
                    hand.tracker = _new_tld()
                    hand.tracker.init(small, tuple(int(v * TRACK_SCALE) for v in found[side]))
                    hand.box = found[side]
                    ok = True
            if ok and hand.box is not None:
                x, y, w, h = hand.box
                hand.add_point((x + w // 2, y + h // 2))
            else:
                hand.add_point(None)
        return fg

    def trajectory_image(self) -> np.ndarray:
        """White on black, 1280x720, like the training images in Drive data/train/*.jpg."""
        img = np.zeros((FRAME_H, FRAME_W), np.uint8)
        for hand in self.hands.values():
            draw_polyline(img, hand.points, 255)
        return img

    def annotate(self, frame, word: str | None = None):
        out = frame.copy()
        for pts in self.arms:
            cv2.polylines(out, [pts], True, (0, 255, 255), 1)
        for side, hand in self.hands.items():
            draw_polyline(out, hand.points, COLOURS[side], 3)
            if hand.box:
                x, y, w, h = hand.box
                cv2.rectangle(out, (x, y), (x + w, y + h), COLOURS[side], 2)
        if word:
            cv2.putText(out, word, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(out, word, (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 3, cv2.LINE_AA)
        return out


def read_frames(path: str, max_frames: int | None = None):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and n >= max_frames):
            break
        n += 1
        yield cv2.resize(frame, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
    cap.release()


def video_to_trajectory(path: str, bg_learn_frames: int = BG_LEARN_FRAMES) -> tuple[np.ndarray, int]:
    pipe = Pipeline2015(bg_learn_frames)
    n = 0
    for frame in read_frames(path):
        pipe.step(frame)
        n += 1
    return pipe.trajectory_image(), n
