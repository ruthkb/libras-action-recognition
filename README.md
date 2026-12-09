# libras-action-recognition

Recognising dynamic signs of **Libras** (Língua Brasileira de Sinais, Brazilian Sign Language) from video, twice:

- **`original/`**: a faithful **reimplementation** of my 2015 undergraduate project, a hand-trajectory pipeline with
  HOG features and an SVM;
- **`modern/`**: the same task, the same videos and the same folds, solved the 2026 way, with MediaPipe hand and
  pose landmarks and a small GRU.

## The story

In 2015 my final-year project at UFMG (*Reconhecimento de ações aplicado à tradução da Língua Brasileira de Sinais*,
advisor Prof. William Robson Schwartz) was a prototype that watched someone sign one of 10 words and wrote the word in
Portuguese, over the video, with the trajectory of the hands drawn on it. It scored 89.2 % in 5-fold cross-validation
on 250 videos I recorded with four other people.

Later, a computer holding the code and the dataset was formatted without my consent. What survived was in Google Drive:
the slides, the poster, the result spreadsheets, a set of trajectory images, and one C++ development snapshot of the
detection-and-tracking stage. **[METHOD.md](METHOD.md)** reconstructs the pipeline from those sources and tags every
claim with where it came from. It also lists everything that had to be assumed.

> **`original/` is a reimplementation from the written description and the surviving snapshot. It is not the
> recovered 2015 code.** The HOG/SVM half of the 2015 code did not survive at all.

## Data

The 2015 videos are gone, so both pipelines run on **[MINDS-Libras](https://zenodo.org/records/2667329)**
(Rezende, Almeida & Guimarães, *Neural Computing and Applications*, 2021; **CC BY 4.0**). It is 20 signs, 12 signers,
5 takes each, recorded against a green chroma-key background at 1920×1080.

None of the five 2015 words that survive by name (*saudade, família, feliz, domingo, oi*) are in MINDS-Libras, so the
subset copies the **shape** of the 2015 dataset instead: **5 signers × 10 signs × 5 takes = 250 videos**.

- Signs: the first ten alphabetically, *acontecer, aluno, amarelo, américa, aproveitar, bala, banco, banheiro, barulho,
  cinco*. They were fixed before running anything, so none were picked for being easy.
- Signers 01, 02, 05, 06, 08: the first five with every take (3, 4 and 9 have gaps; 7 has extra takes).

`scripts/fetch_minds_libras.py` fetches only those 250 clips (~10 GB) out of the 65 GB of per-signer zips, using HTTP
range requests. **No video, landmark file or trajectory image is committed**: `data/` is git-ignored.

Datasets considered and not used:

| Dataset | Why not |
|---|---|
| V-LIBRASIL (UFPE, 1 364 signs, 3 signers) | Its IEEE DataPort page forbids redistribution and commercial use. That contradicts its own "CC BY" field, download needs a subscription, and 3 takes per sign cannot reproduce a 25-takes-per-class protocol |
| The surviving 2015 clips in Drive | They are incomplete (a few signers, some word ids unknown) and show other people's faces; they stay private |

To record your own samples, in the same folder layout, run `scripts/record_webcam.py` (below).

## Results

| | 2015 (reported, lost dataset) | Original pipeline, reimplemented | Modern pipeline |
|---|---|---|---|
| Method | BG subtraction + arm heuristics + TLD → trajectory image → HOG + RBF SVM | same, rebuilt in Python | MediaPipe hand/pose landmarks → bidirectional GRU |
| Data | 5 people × 10 words × 5 takes = 250, own recordings | same shape, MINDS-Libras | same videos and folds |
| Accuracy, 5-fold by signer (unseen person) | not reported | **24.0 % ± 3.6** | **94.8 % ± 4.5** |
| Folds by signer | | 20 / 30 / 22 / 22 / 26 | 90 / 100 / 100 / 94 / 90 |
| Accuracy, 5-fold random (people mixed) | 89.2 % (90/86/86/86/98)¹ | **32.0 % ± 2.8** | **100.0 % ± 0.0** |
| Folds random | | 30 / 36 / 28 / 34 / 32 | 100 / 100 / 100 / 100 / 100 |
| Per-frame latency (CPU, steady state) | "real time" (no figure) | 124 ms (8.1 fps) | 148 ms (6.7 fps) |
| Classification at end of sign | | 26 ms (HOG + SVM) | 19 ms (GRU) |
| Batch feature extraction (parallel workers on a memory-starved laptop) | | ~1.1 s per frame per worker, 6 workers (TLD dominates) | ~0.4 s per frame per worker, 3 workers |
| Training | | SVM + 3x3 grid search: 9 s on 250 clips | 219 k-parameter GRU, 100 epochs: ~124 s per fold |
| Data needed | 25 takes per word, static background, signer still for the first 50 frames | same constraints | no background or warm-up constraint; pretrained hand/pose detectors carry most of the load |

¹ Mean of the five folds reported in 2015; how those folds were made is not recorded.

Latency: one process, CPU only, Intel Core i7-1360P laptop, 6 videos (807 frames), after warm-up. `results/COMPARISON.md` and the JSON files next to it hold the raw numbers and confusion matrices.

**These numbers are not comparable with 2015.** The signers, words, camera, background and video quality all differ,
and the 2015 dataset cannot be re-run. The fair comparison is **between the two columns on the right**: same 250
videos, same folds.

Two protocols, because the 2015 sources do not say how the folds were made:

- **by signer**: train on 4 people, test on the 5th. It answers "does it work for someone it has never seen?";
- **random**: stratified by word, with people mixed across folds, so the test person also appears in training. This is
  easier, and closer to what a quick 2015 experiment would have done.

### What the numbers say

- **The 2015 method does not survive the move to new data.** The same pipeline that scored 89.2 % on the 2015
  recordings reaches **24 %** on unseen signers and **32 %** with people mixed (chance is 10 %). The trajectory images
  show why (`data/cache/original/trajectories/`). OpenCV's TLD re-detects the hand somewhere else every few frames, and
  these jumps draw long straight strokes that dominate the HOG descriptor. The same word looks different from one
  signer to the next. Three things probably made 2015 work much better:
  - a different TLD implementation (`motld`) that may have jumped less;
  - recordings made for the pipeline: plain background, framing and start pose chosen by the author;
  - hyper-parameters tuned on that data. The HOG/SVM settings were not recorded, so this reimplementation had to guess them.

  This result does **not** show that the 2015 number was wrong. It shows how fragile hand-crafted pipelines are
  once the data changes.
- **Landmarks remove the fragile part.** With pretrained hand and pose detectors the trajectory is clean, and a small
  GRU reaches **94.8 % on people it has never seen**. Ten of its 13 errors are two confusions: *banheiro* read as
  *aproveitar* (5) and *cinco* read as *barulho* (5). The confusion matrices are in `results/modern_minds.json`. Its 100 % on random folds shows that, once a person is in the training
  set, these 10 MINDS-Libras signs are easy.
- **Speed is similar, for different reasons.** Both run at about 7–8 frames per second on a laptop CPU. The 2015
  pipeline's cost depends on how long the TLD trackers are active: from ~0.1 s to over 1 s per frame. The modern
  cost is steady and mostly MediaPipe. Neither is the "real time" of 2015. The original C++ `motld` was far faster
  than OpenCV's legacy TLD.
- **Data needs flipped.** The 2015 method needs a controlled scene: a static background and a still signer for the
  first 50 frames. The modern one doesn't, because the detectors were pretrained on millions of images. Its weak
  point is data volume: 200 training clips are enough for 10 signs, not for a vocabulary.

[`modern/FOUNDATION_MODELS.md`](modern/FOUNDATION_MODELS.md) covers what video foundation models and VLMs would change.

## How to run

Python 3.11–3.13, CPU only. A GPU is not needed.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/fetch_minds_libras.py            # 250 videos, ~10 GB, resumable (re-run if a download fails)
python -m original.train_eval --workers 6       # trajectories (cached) + HOG + SVM, both protocols
python -m modern.train_eval --workers 3         # landmarks (cached) + GRU, both protocols
python scripts/benchmark_latency.py             # steady-state ms/frame of both pipelines
python scripts/compare.py                       # writes results/COMPARISON.md
```

Each worker of the 2015 pipeline needs ~300 MB of RAM and ~1 GB committed. On a 16 GB laptop the full run took about
2 h for the 2015 pipeline (OpenCV's TLD) and about 1.5 h for the modern one. Caches in `data/cache/` make re-runs
take minutes.

Translate one video, or the webcam, into an annotated video. This is the 2015 output: the trajectory plus the word.

```powershell
python translate.py data/videos/minds/s01/aluno/01.mp4 --pipeline original --out original.mp4
python translate.py data/videos/minds/s01/aluno/01.mp4 --pipeline modern   --out modern.mp4
python translate.py 0 --pipeline modern          # webcam: SPACE starts and stops a sign
```

Record your own data, for example to bring back the 2015 words:

```powershell
python scripts/record_webcam.py --signer ruth --words saudade familia feliz domingo oi --takes 5
python -m original.train_eval --source own
python -m modern.train_eval   --source own
```

## Layout

```
METHOD.md                  the 2015 method, reconstructed with sources
original/pipeline.py       steps 1-5: MOG2 background subtraction, arm rectangles, hands, TLD, trajectory image
original/train_eval.py     steps 6-7: HOG on the trajectory image, RBF SVM, 5-fold CV
modern/landmarks.py        MediaPipe HandLandmarker + PoseLandmarker features, normalised by shoulder width
modern/train_eval.py       bidirectional GRU over 32 resampled frames, same folds
modern/FOUNDATION_MODELS.md  what video foundation models and VLMs would change
common/dataset.py          video index, sign/signer choice, the two fold protocols
translate.py               video or webcam in, annotated video out
scripts/                   dataset fetch, webcam recorder, latency benchmark, comparison table
results/                   JSON per pipeline and COMPARISON.md (committed; small)
```

## Credits

- MINDS-Libras: T. M. Rezende, S. G. M. Almeida, F. G. Guimarães, *Development and validation of a Brazilian sign
  language database for human gesture recognition*, Neural Computing and Applications 33 (2021). CC BY 4.0.
- TLD: Z. Kalal, K. Mikolajczyk, J. Matas, *Tracking-Learning-Detection*, IEEE TPAMI (2012). The 2015 code used the
  `motld` library (C. Lutz, T. Engesser) and OpenTLD's trajectory drawing. Neither is included here.
- HOG: N. Dalal, B. Triggs (CVPR 2005). SVM: C. Cortes, V. Vapnik (1995).
- MediaPipe (Google, Apache-2.0).
- 2015 advisor: Prof. William Robson Schwartz (DCC/UFMG).

Licence: Apache-2.0 for the code in this repository. Datasets keep their own licences.
