# libras-action-recognition

Recognising dynamic signs of **Libras** (Língua Brasileira de Sinais, Brazilian Sign Language) from video, twice:

- **`original/`**: a faithful **reimplementation** of my 2015 undergraduate project, a hand-trajectory pipeline with
  HOG features and an SVM;
- **`original_cpp/`**: the surviving 2015 C++ code (detection and `motld` tracking), rebuilt in Docker to run on
  video files;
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

### Read this first: two different questions

The 2015 system was built for **controlled recordings**: one room, one camera at a fixed distance, a static
background, an empty scene for the first 50 frames so the background model could learn it, and words chosen so
that movement in depth did not matter. The 2015 videos are lost. Any public dataset breaks most of those
assumptions, so two questions are answered separately:

1. **Is the 2015 method reproduced?** The only part that can be compared with 2015 like for like is the
   **classifier** (HOG + SVM). The 250 trajectory images it was trained on survived in Drive.
2. **How does each approach cope with video it was not designed for?** This is MINDS-Libras: other signers, another
   studio, the signer in frame from the first frame. Here the modern pipeline is the point of the repository.

### 1. The 2015 classifier, on the real 2015 trajectories

`scripts/eval_2015_trajectories.py` runs this repository's HOG + SVM on the 250 surviving 2015 trajectory images
(10 words × 25):

| | 2015 (reported) | Rebuilt HOG + SVM | OpenCV default HOG + SVM |
|---|---|---|---|
| 5-fold, random | **89.2 %** (90/86/86/86/98)¹ | **85.6 %** (78/84/92/90/84) | 85.2 % |
| 5-fold, by blocks of takes (01–05, 06–10, …) | | 81.2 % | 84.4 % |

**The classifier is reproduced within about 4 points.** The rest is plausibly the HOG/SVM parameters, which did not
survive and had to be guessed.

¹ Mean of the five folds reported in 2015; how those folds were made is not recorded.

### 2. End to end on MINDS-Libras: what changed since 2015

Same 250 videos and same folds for every column. "By signer" means trained on 4 people and tested on a 5th it has
never seen.

| | 2015 C++ code (`original_cpp/`) | 2015 method rebuilt in Python (`original/`) | Modern pipeline (`modern/`) |
|---|---|---|---|
| Method | MOG2 + arm heuristics + motld → trajectory image → HOG + SVM | same, with OpenCV's TLD | MediaPipe hand/pose landmarks → bidirectional GRU |
| Accuracy, 5-fold by signer | 9.6 % ± 3.4 (chance) | 24.0 % ± 3.6 | **94.8 % ± 4.5** |
| Folds by signer | | 20 / 30 / 22 / 22 / 26 | 90 / 100 / 100 / 94 / 90 |
| Accuracy, 5-fold random (people mixed) | 9.2 % ± 1.0 | 32.0 % ± 2.8 | **100.0 % ± 0.0** |
| Videos it could not process | 15 of 250 (out of memory or hung); 157 of the rest gave an empty trajectory | none | none |
| Per-frame latency (CPU, steady state) | 2–6 s (tracker count grows without limit) | 124 ms (8.1 fps) | 148 ms (6.7 fps) |
| Classification at end of sign | | 26 ms (HOG + SVM) | 19 ms (GRU) |
| Training | | SVM + 3x3 grid search: 9 s | 219 k-parameter GRU, 100 epochs: ~124 s per fold |
| What it needs from the video | empty scene for 50 frames, fixed camera distance, static background, no depth movement | same | **no background model, warm-up or tuned distance**; signer in frame from the start is fine |

Latency: one process, CPU only, Intel Core i7-1360P laptop, after warm-up. `results/` holds the JSON per pipeline
(with confusion matrices) and `COMPARISON.md`.

**The 2015 column of section 1 and the columns of this table must not be compared.** They answer different
questions on different data.

### What the numbers say

- **The 2015 method works where it was designed to work.** Its classifier, rebuilt, scores 85.6 % on the original
  trajectories.
- **Its first half does not transfer.** It was tuned to one recording setup, and on MINDS-Libras it fails for reasons
  of protocol rather than code:
  - The program learns the background from an **empty scene** in the first 50 frames. MINDS-Libras signers are in
    frame from the start, so the signer becomes background and 157 of 235 trajectories come out empty.
  - The constants (contour ≥ 5000 px, ROI mass > 140000, 200 px hand boxes, the author's ≥ 140 px filter in `motld`)
    are tied to the 2015 camera and distance.
  - The 2015 words were **chosen so that depth (z) movement does not matter**, because a 2-D trajectory image cannot
    see it. The ten MINDS-Libras signs used here were picked alphabetically, with no such check.
  - The Python rebuild uses OpenCV's TLD in place of `motld`, which jumps between patches; it scores 24 %.
- **The modern pipeline removes all of those constraints.** Pretrained hand and pose detectors, trained on varied
  images, find the hands without a background model, a warm-up or distances tuned to one camera. That is what lets it
  take video from any source. Here it is tested on one other studio, MINDS-Libras; webcam recordings with
  `scripts/record_webcam.py` are the next check. The model reads the hand shape as 21 landmarks per hand with x, y and MediaPipe's relative
  depth z, not a flat drawing of the path. No warm-up or empty scene is needed. Trained on 200 clips, a 219 k-parameter GRU
  reaches **94.8 % on people it has never seen**, and 100 % once the person is in the training set. Ten of its 13
  errors are two confusions: *banheiro* read as *aproveitar* (5) and *cinco* read as *barulho* (5).
- **What has not changed: data volume.** 200 clips are enough for 10 signs, not for a vocabulary. That is where video
  foundation models and sign-language pretraining come in.

[`modern/FOUNDATION_MODELS.md`](modern/FOUNDATION_MODELS.md) covers what video foundation models and VLMs would change.

## Live demo in the browser

[`web/`](web/README.md) runs the modern pipeline on your webcam, on the device: nothing is uploaded. It has three
modes:

- **full translation**: the word plus the hand paths, as the 2015 prototype drew them;
- **background removal**: the 2026 segmenter side by side with the 2015 background subtraction, with the hands and their paths drawn over the cut-out;
- **hand tracking**.

Its features and GRU are checked against the Python ones, with the same predictions on test clips. Run it with
`python -m http.server 8766` from the repository root, then open <http://127.0.0.1:8766/web/>.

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

python scripts/eval_2015_trajectories.py        # classifier on the real 2015 images (put them in data/traj2015/result/)
python scripts/run_motld.py --jobs 6            # the 2015 C++ code on MINDS-Libras (build original_cpp/ first; ~6 h)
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
original_cpp/              the 2015 C++ handtld.cpp in batch mode + Dockerfile (GPL-3.0, links motld; see its README)
modern/landmarks.py        MediaPipe HandLandmarker + PoseLandmarker features, normalised by shoulder width
modern/train_eval.py       bidirectional GRU over 32 resampled frames, same folds
modern/FOUNDATION_MODELS.md  what video foundation models and VLMs would change
common/dataset.py          video index, sign/signer choice, the two fold protocols
translate.py               video or webcam in, annotated video out
web/                       live browser demo (MediaPipe JS + the GRU in plain JavaScript), static files
scripts/                   dataset fetch, webcam recorder, latency benchmark, comparison table,
                           eval_2015_trajectories.py (classifier on the real 2015 images), run_motld.py (C++ on MINDS)
                           export_web.py (weights for web/), export_check_frames.py (frames for web/check.html)
results/                   JSON per pipeline and COMPARISON.md (committed; small)
```

## Credits

- MINDS-Libras: T. M. Rezende, S. G. M. Almeida, F. G. Guimarães, *Development and validation of a Brazilian sign
  language database for human gesture recognition*, Neural Computing and Applications 33 (2021). CC BY 4.0.
- TLD: Z. Kalal, K. Mikolajczyk, J. Matas, *Tracking-Learning-Detection*, IEEE TPAMI (2012). The 2015 code used the
  `motld` library (C. Lutz, T. Engesser, GPLv3) and OpenTLD's trajectory drawing. motld is not included here.
- HOG: N. Dalal, B. Triggs (CVPR 2005). SVM: C. Cortes, V. Vapnik (1995).
- MediaPipe (Google, Apache-2.0).
- 2015 advisor: Prof. William Robson Schwartz (DCC/UFMG).

Licence: Apache-2.0 for the code in this repository, except `original_cpp/handtld_batch.cpp`, which links motld and
is GPL-3.0-or-later. Datasets keep their own licences.
