"""Per-frame body and hand landmarks with MediaPipe Tasks (HandLandmarker + PoseLandmarker).

Replaces 2015 steps 1-5 (background subtraction, arm/hand heuristics, TLD, trajectory image) with learned
keypoint detectors. These do not need a static background or a learning period, and they know left from right.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from common.dataset import DATA

MODELS = DATA / "models"
MODEL_URLS = {  # official MediaPipe models, Apache-2.0
    "hand": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}
POSE_IDX = [0, 11, 12, 13, 14, 15, 16]  # nose, shoulders, elbows, wrists
FEAT_DIM = len(POSE_IDX) * 2 + 2 * 21 * 3 + 2  # pose xy + two hands xyz + 2 presence flags = 142
PROC_W, PROC_H = 1280, 720


def model_path(name: str) -> str:
    p = MODELS / Path(MODEL_URLS[name]).name
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {p.name} ...")
        urllib.request.urlretrieve(MODEL_URLS[name], p)
    return str(p)


class Extractor:
    def __init__(self):
        mode = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path("hand")), running_mode=mode, num_hands=2))
        self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path("pose")), running_mode=mode))
        self.ts = 0

    def close(self):
        self.hands.close()
        self.pose.close()

    def __call__(self, frame_bgr) -> tuple[np.ndarray, object, object]:
        """Return the raw (un-normalised) feature vector for one frame, plus the raw results for drawing."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.ts += 33
        h = self.hands.detect_for_video(image, self.ts)
        p = self.pose.detect_for_video(image, self.ts)
        f = np.zeros(FEAT_DIM, np.float32)
        if p.pose_landmarks:
            lm = p.pose_landmarks[0]
            f[:len(POSE_IDX) * 2] = np.array([[lm[i].x, lm[i].y] for i in POSE_IDX]).ravel()
        o = len(POSE_IDX) * 2
        for lms, hd in zip(h.hand_landmarks, h.handedness):
            # MediaPipe labels handedness as seen in a mirrored selfie image; we keep its label as-is.
            slot = 0 if hd[0].category_name == "Left" else 1
            f[o + slot * 63: o + (slot + 1) * 63] = np.array([[q.x, q.y, q.z] for q in lms]).ravel()
            f[-2 + slot] = 1.0
        return f, h, p


def normalise(seq: np.ndarray) -> np.ndarray:
    """Centre on the shoulder midpoint and scale by shoulder width, per sequence (signer/camera invariance)."""
    seq = seq.copy()
    pose = seq[:, :len(POSE_IDX) * 2].reshape(len(seq), -1, 2)
    ok = pose[:, 1:3].sum(axis=(1, 2)) > 0
    if ok.any():
        sh = pose[ok, 1:3].mean(axis=0)              # (2 shoulders, xy) averaged over time
        centre = sh.mean(axis=0)
        scale = max(float(np.linalg.norm(sh[0] - sh[1])), 1e-3)
    else:
        centre, scale = np.array([0.5, 0.5]), 0.25
    present_pose = (pose.sum(axis=2) != 0)[..., None]
    pose = np.where(present_pose, (pose - centre) / scale, 0)
    seq[:, :len(POSE_IDX) * 2] = pose.reshape(len(seq), -1)
    o = len(POSE_IDX) * 2
    for slot in range(2):
        hand = seq[:, o + slot * 63: o + (slot + 1) * 63].reshape(len(seq), 21, 3)
        present = seq[:, -2 + slot] > 0
        hand[present, :, :2] = (hand[present, :, :2] - centre) / scale
        hand[present, :, 2] = hand[present, :, 2] / scale
        seq[:, o + slot * 63: o + (slot + 1) * 63] = hand.reshape(len(seq), -1)
    return seq


def video_to_landmarks(path: str) -> np.ndarray:
    ex = Extractor()
    cap = cv2.VideoCapture(str(path))
    feats = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        feats.append(ex(frame)[0])
    cap.release()
    ex.close()
    return np.stack(feats) if feats else np.zeros((1, FEAT_DIM), np.float32)
