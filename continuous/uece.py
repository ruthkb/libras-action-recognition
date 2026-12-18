"""LIBRAS-EQT-UECE loader: annotations, landmark files, per-frame features and data splits.

Dataset: LIBRAS-EQT-UECE (Moraes et al., UECE, 2026), Zenodo record 21398895, CC BY-NC 4.0 (research only).
Nothing from it is committed to this repository; everything lives under data/uece/ (git-ignored).

What the release contains, as read from the files themselves (the README does not describe them):

* ``Landmarks.zip`` (774 MB) has two trees with the same 5,335 recordings, one ``.npy`` per recording:
  - ``Libras-EQT-UECE (Landmarks)/<n>_<label>/INFORMANTE <k>/IMG_<id>.npy``: float32 ``(T, 318)`` =
    56 face points x (x, y, z), then 6 pose points (shoulders, elbows, wrists = MediaPipe 11-16) x (x, y, z, visibility),
    then two hands x 21 points x (x, y, z). Absent hands are zeros. 12 recordings are missing from this tree.
  - ``Libras-EQT-UECE (Hand Landmarks)/...``: float32 ``(T, 126)``, the hand block only.
  Coordinates are image-normalised (0-1), as MediaPipe outputs them. T is 33-279 frames (median 103).
* The partitions are ``annotations/{train,dev,test}.npy`` inside the 35 GB ``Libras-EQT-UECE-T.zip``. They are pickled
  dicts ``{fileid: {"fileid", "signer", "original_info": [{"label_gloss": [], "label_char": [...]}]}}``.
  ``label_gloss`` is always empty, so the targets are the **Portuguese words** in ``label_char`` (e.g. "A luz caiu em
  alguns cômodos."), not Libras glosses. 3,202 / 1,068 / 1,065 recordings; 176 labels, 132 of them multi-word
  (2-11 words), 44 single signs. The official split is random over recordings: all 5 signers and all 176 labels
  appear in train, dev and test.

``fetch_annotations`` reads only those three members (61 KB) with HTTP range requests at fixed offsets and checks
their SHA-256, so the 35 GB zip is never downloaded. ``load_annotations`` unpickles them with an allow-list
(numpy's array reconstruction only), so no code from the file can run; ``allow_pickle=True`` is never used.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import random
import re
import unicodedata
import zipfile
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.lib.format as npformat

from common.dataset import DATA

UECE = DATA / "uece"
ZENODO_T_ZIP = "https://zenodo.org/api/records/21398895/files/Libras-EQT-UECE-T.zip/content"
# (offset of the deflated data, compressed size, sha256 of the inflated .npy) in record 21398895 (immutable).
ANNOTATIONS = {
    "train": (267, 33161, "03c7546e29b592899619f683cd339256381c6acd7b93ae163676d913bd0d96e3"),
    "dev": (33541, 13879, "d98cb6c1b4eb3da3f6efd25ca1c0956ba30f575b27a11a2af40d040d363d639e"),
    "test": (47534, 13796, "2c49c7069bb6bc8cf46ae34e8515f5acad81613f645d08c924a917bbb3e49d94"),
}
PARTS = ("train", "dev", "test")

FACE_N = 56
FULL_DIM = FACE_N * 3 + 6 * 4 + 2 * 21 * 3   # 318
HAND_DIM = 2 * 21 * 3                       # 126


# ----------------------------------------------------------------------------------------------- annotations

def fetch_annotations(root: Path = UECE) -> Path:
    """Download annotations/{train,dev,test}.npy (61 KB total) from the 35 GB zip with HTTP range requests."""
    import requests

    out = root / "annotations"
    out.mkdir(parents=True, exist_ok=True)
    for part, (off, size, sha) in ANNOTATIONS.items():
        p = out / f"{part}.npy"
        if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest() == sha:
            continue
        r = requests.get(ZENODO_T_ZIP, headers={"Range": f"bytes={off}-{off + size - 1}"}, timeout=60)
        r.raise_for_status()
        if len(r.content) != size:
            raise RuntimeError(f"{part}: expected {size} bytes, got {len(r.content)} (HTTP {r.status_code}); "
                               "the server may not support range requests from this network")
        data = zlib.decompress(r.content, -15)
        if hashlib.sha256(data).hexdigest() != sha:
            raise RuntimeError(f"{part}.npy checksum mismatch: the Zenodo record changed; see continuous/uece.py")
        p.write_bytes(data)
        print(f"fetched {p} ({len(data)} bytes)")
    return out


class _NumpyOnlyUnpickler(pickle.Unpickler):
    """Unpickler that can rebuild numpy object arrays of dicts/lists/str and nothing else."""
    ALLOWED = {("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
               ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from an annotation file")
        return super().find_class(module, name)


def safe_load_pickled_npy(path: Path):
    with open(path, "rb") as f:
        version = npformat.read_magic(f)
        (npformat.read_array_header_1_0 if version == (1, 0) else npformat.read_array_header_2_0)(f)
        obj = _NumpyOnlyUnpickler(f).load()
    return obj.item() if isinstance(obj, np.ndarray) and obj.shape == () else obj


@dataclass(frozen=True)
class Entry:
    fileid: str
    part: str          # official partition: train / dev / test
    signer: str        # "INFORMANTE 1" .. "INFORMANTE 5"
    img: str           # "IMG_3311"
    words: tuple       # cleaned Portuguese words (targets)
    label: str         # original label text (for matching folders and for display)


_PUNCT = ".,;:!?…\"'()[]"


def clean_word(w: str) -> str:
    w = unicodedata.normalize("NFC", w).strip().lower().strip(_PUNCT)
    return w


def ascii_key(s: str) -> str:
    """Lower-case ASCII letters and digits only. Accented letters are dropped, not transliterated, so the key is the
    same whether a zip tool decoded the folder names correctly or produced mojibake (which is always non-ASCII)."""
    return re.sub(r"[^a-z0-9]", "", "".join(c for c in s.lower() if ord(c) < 128))


def load_annotations(root: Path = UECE) -> list[Entry]:
    ann = root / "annotations"
    out = []
    for part in PARTS:
        f = ann / f"{part}.npy"
        if not f.exists():                                  # as named when extracted from the zip by hand
            f = next(iter(sorted(ann.glob(f"*annotations__{part}.npy"))), f)
        d = safe_load_pickled_npy(f)
        for k, v in d.items():
            if k == "prefix" or not isinstance(v, dict):
                continue
            m = re.search(r"(INFORMANTE \d+)\s*_(IMG_\d+)\s*$", v["fileid"], re.S)
            if not m:
                raise ValueError(f"unexpected fileid {v['fileid']!r}")
            toks = [t for t in v["original_info"][0]["label_char"] if t.strip()]
            words = tuple(w for w in (clean_word(t) for t in toks) if w)
            out.append(Entry(v["fileid"], part, v["signer"].strip(), m.group(2), words, " ".join(toks)))
    return out


# ----------------------------------------------------------------------------------------------- landmark files

class LandmarkStore:
    """Index of the landmark .npy files, from the extracted folder or straight from Landmarks.zip."""

    def __init__(self, src: Path):
        self.src = Path(src)
        self.zip = zipfile.ZipFile(self.src) if self.src.is_file() else None
        names = ([n for n in self.zip.namelist() if n.endswith(".npy")] if self.zip else
                 [str(p.relative_to(self.src)).replace("\\", "/") for p in self.src.rglob("*.npy")])
        self.by_key: dict[tuple, dict] = defaultdict(dict)       # (class, signer, img) -> {"full"/"hand": name}
        self.by_img: dict[tuple, list] = defaultdict(list)       # (signer, img) -> [class keys]
        for n in sorted(names):
            parts = n.split("/")
            if len(parts) < 4:
                continue
            tree = "hand" if "hand landmarks" in parts[-4].lower() else "full"
            cls = re.sub(r"^\d+_", "", parts[-3])
            key = (ascii_key(cls), ascii_key(parts[-2]), parts[-1][:-4])
            self.by_key[key].setdefault(tree, n)                 # duplicate class folders: keep the first
            if key not in self.by_img[key[1:]]:
                self.by_img[key[1:]].append(key)

    def find(self, e: Entry) -> dict | None:
        key = (ascii_key(e.label), ascii_key(e.signer), e.img)
        if key in self.by_key:
            return self.by_key[key]
        cands = self.by_img.get(key[1:], [])
        return self.by_key[cands[0]] if len(cands) == 1 else None

    def load(self, name: str) -> np.ndarray:
        if self.zip:
            import io
            return np.load(io.BytesIO(self.zip.read(name)), allow_pickle=False)
        return np.load(self.src / name, allow_pickle=False)


def find_landmarks(root: Path = UECE) -> Path:
    """Extracted folder if there is one (anything holding 'Libras-EQT-UECE (Landmarks)'), else Landmarks.zip."""
    for d in sorted(root.glob("**/Libras-EQT-UECE (*Landmarks)")):
        if d.is_dir():
            return d.parent
    for z in [root / "Landmarks.zip", *sorted(root.glob("*.zip"))]:
        if z.is_file():
            return z
    raise FileNotFoundError(f"no Landmarks.zip or extracted Landmarks folder under {root}")


# ----------------------------------------------------------------------------------------------- features

def _modern():
    from modern.landmarks import FEAT_DIM, POSE_IDX, normalise
    return FEAT_DIM, POSE_IDX, normalise


def to_features(arr: np.ndarray, face: bool = True) -> np.ndarray:
    """UECE frame vectors -> the modern/ layout (pose xy, two hands xyz, presence flags), normalised with
    modern.landmarks.normalise (shoulder centre and width), plus the 56 face points (xy) normalised the same way."""
    FEAT_DIM, POSE_IDX, normalise = _modern()
    arr = np.nan_to_num(arr.astype(np.float32))
    T = len(arr)
    if arr.shape[1] == FULL_DIM:
        fc = arr[:, :FACE_N * 3].reshape(T, FACE_N, 3)
        pose = arr[:, FACE_N * 3:FACE_N * 3 + 24].reshape(T, 6, 4)
        hands = arr[:, FACE_N * 3 + 24:]
    elif arr.shape[1] == HAND_DIM:
        fc, pose, hands = np.zeros((T, FACE_N, 3), np.float32), np.zeros((T, 6, 4), np.float32), arr
    else:
        raise ValueError(f"unexpected landmark width {arr.shape[1]}")
    m = np.zeros((T, FEAT_DIM), np.float32)
    face_ok = np.abs(fc[..., :2]).sum(axis=(1, 2)) > 0
    m[face_ok, 0:2] = fc[face_ok, :, :2].mean(axis=1)            # head centre stands in for the nose (point 0)
    m[:, 2:2 + 12] = pose[:, :, :2].reshape(T, 12)               # MediaPipe 11-16, same order as POSE_IDX[1:]
    o = len(POSE_IDX) * 2
    m[:, o:o + HAND_DIM] = hands
    for slot in range(2):
        m[:, -2 + slot] = (np.abs(hands[:, slot * 63:(slot + 1) * 63]).sum(axis=1) > 0).astype(np.float32)
    centre, scale = _centre_scale(m, len(POSE_IDX))
    m = normalise(m)
    if not face:
        return m
    f = np.where(face_ok[:, None, None], (fc[..., :2] - centre) / scale, 0).reshape(T, -1)
    return np.concatenate([m, f.astype(np.float32)], axis=1)


def _centre_scale(m: np.ndarray, n_pose: int):
    """The centre and scale modern.landmarks.normalise uses (kept in step with it)."""
    pose = m[:, :n_pose * 2].reshape(len(m), -1, 2)
    ok = pose[:, 1:3].sum(axis=(1, 2)) > 0
    if ok.any():
        sh = pose[ok, 1:3].mean(axis=0)
        return sh.mean(axis=0), max(float(np.linalg.norm(sh[0] - sh[1])), 1e-3)
    return np.array([0.5, 0.5]), 0.25


def xy_columns(dim: int, face: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Indices of x and y columns in a feature vector from to_features (for geometric augmentation)."""
    FEAT_DIM, POSE_IDX, _ = _modern()
    xs, ys = [], []
    for i in range(len(POSE_IDX)):
        xs.append(2 * i); ys.append(2 * i + 1)
    o = len(POSE_IDX) * 2
    for p in range(42):
        xs.append(o + 3 * p); ys.append(o + 3 * p + 1)
    if face:
        for p in range(FACE_N):
            xs.append(FEAT_DIM + 2 * p); ys.append(FEAT_DIM + 2 * p + 1)
    assert max(ys) < dim
    return np.array(xs), np.array(ys)


@dataclass
class Corpus:
    entries: list          # Entry, one per usable recording
    feats: list            # np.ndarray (T, D) per entry
    source: list           # "full" or "hand" per entry
    missing: int           # annotated recordings without a landmark file

    @property
    def vocab(self) -> list[str]:
        return sorted({w for e in self.entries for w in e.words})


def build_corpus(root: Path = UECE, face: bool = True, cache: bool = True, fetch: bool = True) -> Corpus:
    if fetch and not all((root / "annotations" / f"{p}.npy").exists() for p in PARTS):
        fetch_annotations(root)
    entries = load_annotations(root)
    cpath = root / "cache" / f"features_v1_{'face' if face else 'noface'}.npz"
    meta_path = cpath.with_suffix(".json")
    if cache and cpath.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        z = np.load(cpath, allow_pickle=False)
        X, off = z["X"], z["offsets"]
        keep = {k: i for i, k in enumerate(meta["fileids"])}
        ents = [e for e in entries if f"{e.part}/{e.fileid}" in keep]
        idx = [keep[f"{e.part}/{e.fileid}"] for e in ents]
        return Corpus(ents, [X[off[i]:off[i + 1]] for i in idx], [meta["source"][i] for i in idx], meta["missing"])

    store = LandmarkStore(find_landmarks(root))
    ents, feats, source, missing = [], [], [], 0
    for i, e in enumerate(entries, 1):
        hit = store.find(e)
        if not hit:
            missing += 1
            continue
        tree = "full" if "full" in hit else "hand"
        feats.append(to_features(store.load(hit[tree]), face=face))
        ents.append(e); source.append(tree)
        if i % 500 == 0:
            print(f"  features {i}/{len(entries)}", flush=True)
    print(f"{len(ents)} recordings with landmarks ({source.count('hand')} hand-only), {missing} without", flush=True)
    if cache:
        cpath.parent.mkdir(parents=True, exist_ok=True)
        off = np.cumsum([0] + [len(f) for f in feats])
        np.savez(cpath, X=np.concatenate(feats).astype(np.float32), offsets=off)
        meta_path.write_text(json.dumps({"fileids": [f"{e.part}/{e.fileid}" for e in ents], "source": source,
                                         "missing": missing}, ensure_ascii=False), encoding="utf-8")
    return Corpus(ents, feats, source, missing)


# ----------------------------------------------------------------------------------------------- splits

SIGNERS = [f"INFORMANTE {k}" for k in range(1, 6)]


def split(corpus: Corpus, name: str, seed: int = 0) -> dict[str, list[int]]:
    """Indices for train / dev / test.

    official      the dataset's own partitions (random over recordings; every sentence and signer is seen in training)
    signer-<k>    signer k is the test set and the next signer the dev set; trained on the other three
    unseen        about 20 % of the multi-word sentences are never seen in training (test) or only in dev; every
                  word of a held-out sentence still occurs in training, so it can be recognised as a new word order
    unseen-<k>    the same with another random choice of held-out sentences (seed k; ``unseen`` is ``unseen-<seed>``)
    """
    E = corpus.entries
    if name == "official":
        return {p: [i for i, e in enumerate(E) if e.part == p] for p in PARTS}
    if name.startswith("signer-"):
        k = int(name.split("-")[1])
        test, dev = SIGNERS[k - 1], SIGNERS[k % 5]
        return {"train": [i for i, e in enumerate(E) if e.signer not in (test, dev)],
                "dev": [i for i, e in enumerate(E) if e.signer == dev],
                "test": [i for i, e in enumerate(E) if e.signer == test]}
    if name == "unseen" or name.startswith("unseen-"):
        if name.startswith("unseen-"):
            seed = int(name.split("-")[1])
        sents = sorted({e.words for e in E})
        multi = [s for s in sents if len(s) > 1]
        random.Random(seed).shuffle(multi)
        held: dict[tuple, str] = {}
        counts = Counter(w for s in sents for w in s)
        n_test, n_dev = round(0.13 * len(multi)), round(0.07 * len(multi))
        for s in multi:
            if len(held) >= n_test + n_dev:
                break
            if all(counts[w] > 1 for w in s):          # every word stays in some training sentence
                held[s] = "test" if sum(v == "test" for v in held.values()) < n_test else "dev"
                for w in s:
                    counts[w] -= 1
        return {p: [i for i, e in enumerate(E) if held.get(e.words, "train") == p] for p in PARTS}
    raise ValueError(f"unknown split {name!r}")
