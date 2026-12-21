"""Pilot: new sentences signed by "avatars", made by joining real recordings of isolated signs (landmarks only).

The continuous model never sees pixels, only points, so an avatar here is a set of points: one real signer's movement,
with another body and another way of moving. No 3D engine and no VLibras: its terms of use (27 August 2026) allow
accessibility translation only, and call any other use of the tool or its avatars unauthorised.

    python -m continuous.avatars            # 20 sentences x 3 avatars from the cached MINDS-Libras landmarks (CC BY 4.0)
                                            # -> data/avatars/ (git-ignored) and results/continuous/avatars_pilot.json

``compose`` is what a training run would call: it trims the rest position, joins the signs with a transition whose
length depends on the distance the hands travel, and varies body and movement. It reads the normalised features of
modern/landmarks.py (142 columns), with or without the 112 face columns of continuous/uece.py.

What it cannot give: facial grammar, use of space, real coarticulation (a sign changing because of its neighbour), or
the order a signer would choose. It can only complement real sentences, never be the test set.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from common.dataset import CACHE, DATA, RESULTS
from modern.landmarks import FEAT_DIM, POSE_IDX, normalise

N_POSE = len(POSE_IDX)
O = 2 * N_POSE                      # first hand column
WRIST = (5, 6)                      # pose points of the wrists; hand slot 0 sits on point 5, slot 1 on point 6
REST_Y = 2.0                        # wrist height (shoulder widths below the shoulders) under which a hand rests
FPS = 30
# Length of real UECE recordings against their number of pseudo-glosses (5,095 recordings, least squares), minus about
# 14 frames at rest (measured on a single recording). In a sentence a sign takes far less time than in isolation.
SENTENCE_FRAMES, SIGN_FRAMES, REST_FRAMES = 61.5, 15.5, 14

# Written for this pilot from the 10 cached signs. They test the movement, not the language: no signer reviewed them.
SENTENCES = """BANCO AMARELO|ALUNO BANCO|CINCO ALUNO|CINCO BALA|BALA AMARELO|BANHEIRO BARULHO|BARULHO ACONTECER
ALUNO BANHEIRO|ALUNO APROVEITAR|AMERICA ALUNO|AMERICA BANCO|CINCO BANCO AMARELO|ALUNO CINCO BALA
BANHEIRO BARULHO ACONTECER|ALUNO BALA APROVEITAR|AMERICA CINCO ALUNO|ALUNO BARULHO BANHEIRO
CINCO ALUNO BANCO AMARELO|BANCO BARULHO ACONTECER|CINCO ALUNO BALA APROVEITAR""".replace("\n", "|").split("|")


@dataclass(frozen=True)
class Avatar:
    """One body and one way of moving. 1.0 everywhere = the real signer, unchanged."""
    width: float = 1.0        # horizontal size of body and movement (build, or a slight turn from the camera)
    height: float = 1.0       # vertical size
    hand: float = 1.0         # hand size
    amplitude: float = 1.0    # how far each sign moves around its own mean position
    speed: float = 1.0

    @staticmethod
    def random(rng: np.random.Generator) -> "Avatar":
        u = lambda s: float(np.clip(1 + s * rng.standard_normal(), 1 - 2 * s, 1 + 2 * s))
        return Avatar(u(0.07), u(0.06), u(0.05), u(0.08), u(0.14))


def _resample(x: np.ndarray, n: int) -> np.ndarray:
    """Linear in time, but a hand only blends between two frames that both have it (absent = zeros)."""
    pos = np.linspace(0, len(x) - 1, max(n, 2))
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(x) - 1)
    w = (pos - lo)[:, None].astype(np.float32)
    out = (1 - w) * x[lo] + w * x[hi]
    near = x[np.round(pos).astype(int)]
    for s in range(2):
        both = (x[lo, FEAT_DIM - 2 + s] > 0) & (x[hi, FEAT_DIM - 2 + s] > 0)
        cols = np.r_[O + 63 * s:O + 63 * (s + 1), FEAT_DIM - 2 + s]
        out[np.ix_(~both, cols)] = near[np.ix_(~both, cols)]
    return out.astype(np.float32)


def active(x: np.ndarray, margin: int = 3) -> slice:
    """The stretch in which at least one wrist is above the rest position."""
    up = (x[:, [2 * w + 1 for w in WRIST]] < REST_Y).any(axis=1)
    i = np.flatnonzero(up)
    if not len(i):
        return slice(0, len(x))
    return slice(max(0, i[0] - margin), min(len(x), i[-1] + 1 + margin))


def vary(x: np.ndarray, a: Avatar, rng: np.random.Generator | None = None) -> np.ndarray:
    """The same sign by another body: every point is scaled together, so a hand that touches the face still does."""
    x = x.copy()
    jitter = 1.0 if rng is None else float(np.clip(1 + 0.07 * rng.standard_normal(), 0.85, 1.15))
    x = _resample(x, round(len(x) / (a.speed * jitter)))
    pose = x[:, :O].reshape(len(x), N_POSE, 2)
    for s, w in enumerate(WRIST):
        on = x[:, FEAT_DIM - 2 + s] > 0
        hand = x[:, O + 63 * s:O + 63 * (s + 1)].reshape(len(x), 21, 3)
        up = pose[:, w, 1] < REST_Y
        move = np.zeros((len(x), 2), np.float32)
        if up.sum() > 2:
            near_face = np.clip((0.4 - pose[:, w, 1]) / 0.6, 0, 1)[:, None]        # keep contact with the face
            soft = np.convolve(up.astype(np.float32), np.ones(9) / 9, "same")[:, None]
            move = (a.amplitude - 1) * (pose[:, w] - pose[up, w].mean(axis=0)) * (1 - near_face) * soft
        pose[:, w] += move
        pose[:, w - 2] += move / 2                                                # the elbow follows half the way
        root = hand[on, :1]
        hand[on] = root + (hand[on] - root) * a.hand
        hand[on, :, :2] += move[on, None]
        hand[on, :, 0] *= a.width
        hand[on, :, 1] *= a.height
        x[:, O + 63 * s:O + 63 * (s + 1)] = hand.reshape(len(x), -1)
    pose[..., 0] *= a.width
    pose[..., 1] *= a.height
    x[:, :O] = pose.reshape(len(x), -1)
    if x.shape[1] > FEAT_DIM:                                                     # face points (xy pairs)
        x[:, FEAT_DIM::2] *= a.width
        x[:, FEAT_DIM + 1::2] *= a.height
    return x


def transition(a: np.ndarray, b: np.ndarray, speed: float) -> np.ndarray:
    """Frames between the last frame ``a`` of a sign and the first frame ``b`` of the next. Smooth start and stop; as
    long as the farther-travelling wrist needs at ``speed`` (shoulder widths per frame)."""
    dist = max(np.linalg.norm(a[2 * w:2 * w + 2] - b[2 * w:2 * w + 2]) for w in WRIST)
    n = int(np.clip(round(1.875 * dist / speed), 3, 20))                           # 1.875 = peak / mean speed of the curve
    t = (np.arange(1, n + 1) / (n + 1))[:, None]
    s = 10 * t ** 3 - 15 * t ** 4 + 6 * t ** 5
    out = ((1 - s) * a + s * b).astype(np.float32)
    for k, w in enumerate(WRIST):
        cols, flag = slice(O + 63 * k, O + 63 * (k + 1)), FEAT_DIM - 2 + k
        ha, hb = a[flag] > 0, b[flag] > 0
        if ha and hb:
            out[:, flag] = 1
            continue
        out[:, cols], out[:, flag] = 0, 0
        for has, src, keep in ((ha, a, t[:, 0] < 0.5), (hb, b, t[:, 0] >= 0.5)):   # seen on one side only: carried by the
            if has:                                                               # wrist for the nearer half
                hand = np.repeat(src[cols].reshape(1, 21, 3), n, axis=0)
                hand[..., :2] += (out[:, 2 * w:2 * w + 2] - src[2 * w:2 * w + 2])[:, None]
                out[keep, cols], out[keep, flag] = hand[keep].reshape(-1, 63), 1
    return out


def compose(signs: list[np.ndarray], avatar: Avatar = Avatar(), rng: np.random.Generator | None = None,
            speed: float = 0.17, sentence_pace: bool = True) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """One sentence from the normalised recordings of its signs (same signer). Returns the frames and, per transition,
    its (start, end). The hands rise before the first sign and fall after the last, but do not rest in between."""
    parts, joins, n = [], [], 0
    for i, x in enumerate(signs):
        x = vary(x[active(x)], avatar, rng)
        up = np.flatnonzero((x[:, [2 * w + 1 for w in WRIST]] < 0.75 * REST_Y).any(axis=1))
        if len(up):                                                               # inner edges: cut the way up / down
            x = x[(up[0] if i else 0):(up[-1] + 1 if i < len(signs) - 1 else len(x))]
        if parts:
            tr = transition(parts[-1][-1], x[0], speed * avatar.speed)
            joins.append((n, n + len(tr)))
            parts.append(tr)
            n += len(tr)
        parts.append(x)
        n += len(x)
    x = np.concatenate(parts)
    if sentence_pace and len(signs) > 1:
        m = (SENTENCE_FRAMES - REST_FRAMES + SIGN_FRAMES * len(signs)) / avatar.speed
        if m < len(x):
            r = (round(m) - 1) / (len(x) - 1)
            x, joins = _resample(x, round(m)), [(int(a * r), int(np.ceil(b * r))) for a, b in joins]
    return x, joins


# ------------------------------------------------------------------------------------------------------ pilot checks

def load_minds() -> dict:
    out = defaultdict(lambda: defaultdict(list))                                  # signer -> sign -> recordings
    for f in sorted((CACHE / "modern" / "landmarks").glob("minds__*.npy")):
        _, signer, sign, _ = f.stem.split("__")
        out[signer][sign.upper()].append(normalise(np.load(f)))
    return out


def wrist_speed(x: np.ndarray) -> np.ndarray:
    p = x[:, :O].reshape(len(x), N_POSE, 2)[:, WRIST]
    return np.linalg.norm(np.diff(p, axis=0), axis=2).max(axis=1)


def shape_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Mean distance (shoulder widths) between the wrists of two takes of one sign, both stretched to 32 frames."""
    f = lambda x: _resample(x[active(x)], 32)[:, :O].reshape(32, N_POSE, 2)[:, WRIST]
    return float(np.linalg.norm(f(a) - f(b), axis=2).mean())


def checks(data: dict, made: list, rng) -> dict:
    real = np.concatenate([wrist_speed(x[active(x)]) for s in data.values() for v in s.values() for x in v])
    joins = np.concatenate([wrist_speed(m["x"])[max(0, a - 1):b] for m in made for a, b in m["joins"]])
    out = {"wrist_speed_isolated_real_median_p99": [float(np.median(real)), float(np.percentile(real, 99))],
           "wrist_speed_joins_median_p99": [float(np.median(joins)), float(np.percentile(joins, 99))],
           "wrist_speed_sentences_median_p99": [float(f(np.concatenate([wrist_speed(m["x"]) for m in made])))
                                                for f in (np.median, lambda v: np.percentile(v, 99))],
           "frames_per_sentence_median": float(np.median([len(m["x"]) for m in made])),
           "frames_isolated_sign_median": float(np.median([len(x[active(x)]) for s in data.values()
                                                           for v in s.values() for x in v]))}

    d = defaultdict(list)
    for signer, signs in data.items():
        for sign, takes in signs.items():
            d["same person, another take"].append(shape_distance(takes[0], takes[1]))
            d["same take, another avatar"].append(shape_distance(takes[0], vary(takes[0], Avatar.random(rng), rng)))
            d["another person"] += [shape_distance(takes[0], data[o][sign][0]) for o in data if o != signer]
    out["wrist_distance_median"] = {k: float(np.median(v)) for k, v in d.items()}

    ck = CACHE / "modern" / "gru_minds.pt"
    if ck.exists():                                # inference only; this model was trained on these same recordings
        import torch
        from modern.train_eval import SignGRU, predict, resample
        c = torch.load(ck, map_location="cpu", weights_only=True)
        model = SignGRU(len(c["classes"]))
        model.load_state_dict(c["state"])
        model.eval()
        names = [n.upper() for n in c["classes"]]
        acc = {}
        items = [(names.index(sign), x) for s in data.values() for sign, v in s.items() for x in v]
        y = np.array([k for k, _ in items])
        for name, f in (("real", lambda x: x), ("avatar", lambda x: vary(x, Avatar.random(rng), rng))):
            X = np.stack([resample(f(x)) for _, x in items]).astype(np.float32)
            acc[name] = float((predict(model, X) == y).mean())
        out["sign_recogniser_accuracy"] = acc
    return out


# --------------------------------------------------------------------------------------------------------- rendering

FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (5, 9, 10, 11, 12), (9, 13, 14, 15, 16), (13, 17, 18, 19, 20), (0, 17)]
LOOKS = [((70, 110, 200), (90, 60, 40)), ((60, 150, 90), (30, 30, 40)), ((190, 100, 60), (60, 90, 150))]    # shirt, hair


def draw(frame: np.ndarray, look: int, size: int = 420) -> np.ndarray:
    import cv2
    img = np.full((size, size, 3), 244, np.uint8)
    shirt, hair = (tuple(int(v) for v in c[::-1]) for c in LOOKS[look % len(LOOKS)])
    skin, line = (150, 185, 225), (70, 95, 140)
    k = size / 5.6
    P = lambda q: (int(size / 2 + k * q[0]), int(size * 0.40 + k * q[1]))
    p = frame[:O].reshape(N_POSE, 2)
    a = cv2.LINE_AA
    mid = p[1:3].mean(axis=0)
    cv2.fillPoly(img, [np.array([P(p[1]), P(p[2]), P(p[2] * (0.75, 0) + (0, 3.4)), P(p[1] * (0.75, 0) + (0, 3.4))])], shirt, a)
    cv2.line(img, P(p[1]), P(p[2]), shirt, int(k * 0.42), a)
    cv2.line(img, P(mid), P(p[0]), skin, int(k * 0.32), a)
    cv2.ellipse(img, P(p[0] - (0, 0.14)), (int(k * 0.47), int(k * 0.62)), 0, 0, 360, hair, -1, a)
    cv2.ellipse(img, P(p[0]), (int(k * 0.40), int(k * 0.52)), 0, 0, 360, skin, -1, a)
    for dx in (-0.15, 0.15):
        cv2.circle(img, P(p[0] + (dx, -0.08)), max(2, int(k * 0.05)), (50, 40, 40), -1, a)
    cv2.ellipse(img, P(p[0] + (0, 0.2)), (int(k * 0.13), int(k * 0.06)), 0, 0, 180, (60, 60, 130), 2, a)
    for s, w in enumerate(WRIST):
        cv2.line(img, P(p[w - 4]), P(p[w - 2]), shirt, int(k * 0.34), a)
        cv2.line(img, P(p[w - 2]), P(p[w]), skin, int(k * 0.22), a)
        if frame[FEAT_DIM - 2 + s] > 0:
            h = [P(q) for q in frame[O + 63 * s:O + 63 * (s + 1)].reshape(21, 3)[:, :2]]
            cv2.fillPoly(img, [np.array([h[i] for i in (0, 1, 5, 9, 13, 17)])], skin, a)
            for thick, col in ((int(k * 0.13), line), (int(k * 0.08), skin)):
                for f in FINGERS[:5]:
                    cv2.polylines(img, [np.array([h[i] for i in f])], False, col, thick, a)
        else:
            cv2.circle(img, P(p[w]), int(k * 0.15), skin, -1, a)
    return img


def render(sentences: list, path) -> None:
    """All sentences in one video, the avatars side by side, with the gloss below."""
    import cv2
    n_av = max(len(s) for s in sentences)
    size, bar = 420, 60
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s",
                           f"{size * n_av}x{size + bar}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                           "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
    for i, group in enumerate(sentences, 1):
        text = f"{i:02d}/{len(sentences)}  {group[0]['gloss']}"
        for t in range(max(len(m["x"]) for m in group) + 12):
            row = np.concatenate([draw(m["x"][min(t, len(m["x"]) - 1)], j, size) for j, m in enumerate(group)], axis=1)
            cap = np.full((bar, row.shape[1], 3), 40, np.uint8)
            cv2.putText(cap, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            ff.stdin.write(np.concatenate([row, cap]).tobytes())
    ff.stdin.close()
    if ff.wait():
        raise RuntimeError("ffmpeg failed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--avatars", type=int, default=3, help="avatars per sentence")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args(argv)
    data = load_minds()
    if not data:
        raise SystemExit("no cached MINDS landmarks: run scripts/fetch_minds_libras.py and modern.train_eval first")
    rng = np.random.default_rng(args.seed)
    out = DATA / "avatars"
    out.mkdir(parents=True, exist_ok=True)
    groups = []
    for i, gloss in enumerate(SENTENCES):
        group = []
        for signer in rng.permutation(sorted(data))[:args.avatars]:
            takes = [data[signer][g][rng.integers(len(data[signer][g]))] for g in gloss.split()]
            av = Avatar.random(rng)
            x, joins = compose(takes, av, rng)
            np.save(out / f"{i + 1:02d}_{signer}.npy", x)
            group.append({"gloss": gloss, "signer": signer, "x": x, "joins": joins})
        groups.append(group)
    made = [m for g in groups for m in g]
    res = {"source": "MINDS-Libras landmarks (CC BY 4.0), 10 signs, 5 signers", "sentences": len(groups),
           "sequences": len(made), "seconds": round(sum(len(m["x"]) for m in made) / FPS, 1), **checks(data, made, rng)}
    path = RESULTS / "continuous" / "avatars_pilot.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    if not args.no_video:
        render(groups, out / "piloto.mp4")
        print(f"video: {out / 'piloto.mp4'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
