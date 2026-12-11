// Feature extraction, ported line by line from modern/landmarks.py and modern/train_eval.py.
// Any change here must keep web/check.html passing against the Python features.

import { FilesetResolver, HandLandmarker, PoseLandmarker, ImageSegmenter }
  from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/vision_bundle.mjs";

const WASM = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const MODELS = {   // the same official models as modern/landmarks.py (Apache-2.0)
  hand: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
  pose: "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
  seg: "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
};
export const POSE_IDX = [0, 11, 12, 13, 14, 15, 16];   // nose, shoulders, elbows, wrists
export const FEAT_DIM = POSE_IDX.length * 2 + 2 * 21 * 3 + 2;   // 142
export const PROC_W = 1280, PROC_H = 720;   // MINDS-Libras is 16:9; other cameras are centre-cropped to 16:9

export async function createDetectors({ delegate = "GPU", segmenter = true } = {}) {
  const files = await FilesetResolver.forVisionTasks(WASM);
  const base = (url) => ({ modelAssetPath: url, delegate });
  const [hands, pose, seg] = await Promise.all([
    HandLandmarker.createFromOptions(files, { baseOptions: base(MODELS.hand), runningMode: "VIDEO", numHands: 2 }),
    PoseLandmarker.createFromOptions(files, { baseOptions: base(MODELS.pose), runningMode: "VIDEO" }),
    segmenter ? ImageSegmenter.createFromOptions(files, {
      baseOptions: base(MODELS.seg), runningMode: "VIDEO", outputConfidenceMasks: true, outputCategoryMask: false,
    }) : null,
  ]);
  return { hands, pose, seg };
}

// Raw (un-normalised) feature vector for one frame, as Extractor.__call__ in Python.
export function frameFeatures(handRes, poseRes) {
  const f = new Float32Array(FEAT_DIM);
  if (poseRes.landmarks && poseRes.landmarks.length) {
    const lm = poseRes.landmarks[0];
    POSE_IDX.forEach((i, k) => { f[2 * k] = lm[i].x; f[2 * k + 1] = lm[i].y; });
  }
  const o = POSE_IDX.length * 2;
  handRes.landmarks.forEach((lms, n) => {
    // MediaPipe's handedness label, kept as-is (frames are NOT mirrored before detection, as in MINDS-Libras)
    const slot = handRes.handedness[n][0].categoryName === "Left" ? 0 : 1;
    lms.forEach((q, j) => { const b = o + slot * 63 + 3 * j; f[b] = q.x; f[b + 1] = q.y; f[b + 2] = q.z; });
    f[FEAT_DIM - 2 + slot] = 1;
  });
  return f;
}

// Centre on the shoulder midpoint, scale by shoulder width (per sequence). modern/landmarks.py normalise().
export function normalise(seq) {
  const P = POSE_IDX.length, o = 2 * P;
  let n = 0, sx0 = 0, sy0 = 0, sx1 = 0, sy1 = 0;
  for (const f of seq) {
    if (f[2] + f[3] + f[4] + f[5] > 0) { n++; sx0 += f[2]; sy0 += f[3]; sx1 += f[4]; sy1 += f[5]; }
  }
  let cx = 0.5, cy = 0.5, scale = 0.25;
  if (n) {
    sx0 /= n; sy0 /= n; sx1 /= n; sy1 /= n;
    cx = (sx0 + sx1) / 2; cy = (sy0 + sy1) / 2;
    scale = Math.max(Math.hypot(sx0 - sx1, sy0 - sy1), 1e-3);
  }
  return seq.map((f0) => {
    const f = Float32Array.from(f0);
    for (let k = 0; k < P; k++) {
      if (f[2 * k] + f[2 * k + 1] !== 0) { f[2 * k] = (f[2 * k] - cx) / scale; f[2 * k + 1] = (f[2 * k + 1] - cy) / scale; }
    }
    for (let slot = 0; slot < 2; slot++) {
      if (!(f[FEAT_DIM - 2 + slot] > 0)) continue;
      for (let j = 0; j < 21; j++) {
        const b = o + slot * 63 + 3 * j;
        f[b] = (f[b] - cx) / scale; f[b + 1] = (f[b + 1] - cy) / scale; f[b + 2] = f[b + 2] / scale;
      }
    }
    return f;
  });
}

// Linear resampling to T frames. modern/train_eval.py resample().
export function resample(seq, T = 32) {
  const out = [];
  for (let i = 0; i < T; i++) {
    const idx = (i * (seq.length - 1)) / (T - 1);
    const lo = Math.floor(idx), hi = Math.ceil(idx), w = idx - lo;
    const f = new Float32Array(FEAT_DIM);
    for (let d = 0; d < FEAT_DIM; d++) f[d] = (1 - w) * seq[lo][d] + w * seq[hi][d];
    out.push(f);
  }
  return out;
}

// Draw a 16:9 centre crop of `source` into `canvas` (PROC_W × PROC_H). Returns the canvas.
export function crop169(source, canvas, sw, sh) {
  const target = 16 / 9;
  let w = sw, h = sh, x = 0, y = 0;
  if (sw / sh > target) { w = sh * target; x = (sw - w) / 2; } else { h = sw / target; y = (sh - h) / 2; }
  canvas.getContext("2d").drawImage(source, x, y, w, h, 0, 0, canvas.width, canvas.height);
  return canvas;
}
