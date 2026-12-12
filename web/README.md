# web/: the live demo

A static page that runs the modern pipeline on a webcam (or a video file), entirely in the browser. It has three
modes:

- **Full translation**: press *Sign* (or Space), sign one word within 4 s, and read the word plus the top 3.
  The word is written over the video and the hand paths are drawn, as in the 2015 prototype.
- **Background removal**: the 2026 person segmenter against the 2015 background subtraction (learn 50 frames, then
  freeze), with the hands and their paths drawn over the cut-out. In the 2015 mode they are drawn in the 2015 style
  (amber), but the points come from today's hand detector, since the 2015 tracker does not run in a browser. The 2015 mode
  makes it obvious why the old method needed an empty room.
- **Hand tracking**: 21 landmarks per hand plus the trajectory of each hand (last 200 points).

Nothing is uploaded: the camera frames, the landmarks and the classifier all stay on the device. The only
downloads are the static files: MediaPipe's WASM runtime and three models (~12 MB, from jsDelivr and Google's model
bucket), and the GRU weights (`model/gru_minds.bin`, 857 KB).

## Run it locally

From the repository root (camera access needs `localhost` or HTTPS):

```powershell
python -m http.server 8766 --bind 127.0.0.1
```

Then open <http://127.0.0.1:8766/web/>.

## Put it on a static site (GitHub Pages)

Copy `index.html`, `app.js`, `features.js`, `gru.js`, `style.css` and `model/gru_minds.*` plus `model/signs.json`.
GitHub Pages serves HTTPS, so the camera works. To embed it in another page, use an iframe with the camera
allowed:

```html
<iframe src="/demos/libras/" allow="camera" style="width:100%;aspect-ratio:4/3;border:0"></iframe>
```

`check.html`, `model/golden.json` and the `?debug` hook in `app.js` are for development only.

## How it stays faithful to the Python model

- `features.js` ports `modern/landmarks.py` and `resample()` line by line:
  - the same MediaPipe version (Tasks 1.3.0) and the same model files;
  - the same 142 features;
  - frames are **not mirrored** before detection, so handedness matches the training videos (only the display is
    mirrored);
  - non-16:9 cameras are centre-cropped to 16:9, as MINDS-Libras is.
- `gru.js` is the GRU in plain JavaScript: Linear, LayerNorm, exact GELU, bidirectional GRU, mean and Linear. No ML
  runtime is needed.
- `check.html` tests both (run `scripts/export_check_frames.py` first). Results on 2026-12-11:

| Check | Result |
|---|---|
| `gru.js` vs PyTorch, 10 clips | max logit difference 4.8e-7; same prediction 10/10 |
| Landmarks, CPU delegate, 3 clips (355 frames) | hand presence identical; hands within 0.1–0.4 px; pose 2–10 px; same word and confidence (aluno 0.92/0.918, cinco 0.904/0.904, banheiro 0.931/0.931) |
| Landmarks, GPU delegate, 1 clip | presence 96.6 %, hands within 0.9 px; same word (cinco 0.902/0.904) |
| Whole page (`?debug`, banheiro frames through `frame()`) | "banheiro", 92 % |

The demo uses the GPU delegate when available and falls back to CPU.

## Limits

- **Vocabulary.** It knows only the ten MINDS-Libras signs it was trained on: acontecer, aluno, amarelo, américa,
  aproveitar, bala, banco, banheiro, barulho, cinco. The page shows a landmark loop for each sign, taken from one
  MINDS-Libras take.
- **Webcam accuracy is not measured.** The model saw 5 signers in one studio. Light, framing, distance and signing
  speed will all matter.
- **Segmentation is fixed-length.** It records a 4.4 s window, the median MINDS-Libras clip length.
