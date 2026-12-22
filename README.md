# libras-action-recognition

Recognising dynamic signs of **Libras** (Língua Brasileira de Sinais, Brazilian Sign Language) from video, twice:

- **`original/`**: a faithful **reimplementation** of my 2015 undergraduate project, a hand-trajectory pipeline with
  HOG features and an SVM;
- **`original_cpp/`**: the surviving 2015 C++ code (detection and `motld` tracking), rebuilt in Docker to run on
  video files;
- **`modern/`**: the same task, the same videos and the same folds, solved the 2026 way, with MediaPipe hand and
  pose landmarks and a small GRU;
- **`continuous/`**: the next step, whole **sentences** with no marked word boundaries, on LIBRAS-EQT-UECE (a CTC
  model over landmarks; experimental, see [Sentences](#sentences-continuous-recognition-experimental)).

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

## Sentences: continuous recognition (experimental)

Everything above recognises one sign at a time, and someone has to mark where it starts and ends. `continuous/` takes
the next step: a person signs a whole sentence and the model writes it out word by word, with no boundaries given.

**Data.** [LIBRAS-EQT-UECE](https://zenodo.org/records/21398895) (Moraes et al., UECE, 2026; **CC BY-NC 4.0**,
research only). It has 5,335 recordings by 5 signers of 176 labels from a utility-company customer-service domain
("A luz caiu em alguns cômodos", "Quero receber minha fatura pelo e-mail"): 132 sentences of 2-11 words and 44
single signs. Only `Landmarks.zip` (774 MB, MediaPipe face, pose and hand points per frame) is used. The train/dev/test
lists sit inside a separate 35 GB archive. `continuous/uece.py` reads just those three files (61 KB) with HTTP range
requests and checks their SHA-256. They are pickled, so they are loaded with an allow-listed unpickler that cannot
run code from the file. `continuous/uece.py` also documents the file layout, which the dataset README does not.

> **Caveat on the targets.** The release has no Libras glosses: `label_gloss` is empty. The targets are the
> Portuguese words of each sentence (`label_char`). Libras does not sign every Portuguese word (articles, some
> prepositions), so the model learns sentence-level Portuguese from Libras, a step towards translation, not a gloss
> transcription. The word error rate (WER) counts those unsigned words too.

**Model.** Per frame: the `modern/` features (pose, both hands, presence flags, normalised by
`modern.landmarks.normalise`) plus 56 face points, and their frame-to-frame differences (508 numbers). Then a
linear layer, two residual temporal convolutions with one stride-2 pooling, a 2-layer bidirectional GRU and a
per-frame softmax over 166 words + blank, trained with **CTC**. That is about 1.6 M parameters. Training runs on
the GPU when there is one, with mixed precision. Batches of 32 should stay well under 1 GB of VRAM; the run logs
the real peak as `peak_vram_mb`. Augmentation: speed
0.8-1.25x, small rotation, scale and shift, jitter.

**Decoding and metrics.** Greedy (best path) and prefix beam search (width 10, no language model) give the WER.
*Phrase-list* decoding picks the most likely of the 176 known labels by CTC likelihood, as an application that knows
its phrases would; it reports sentence accuracy.

**Splits**, all in `results/continuous_uece.json`:

| Split | Train / test | What it measures |
|---|---|---|
| `official` | the dataset's own lists | random over recordings: every signer and every sentence is seen in training |
| `unseen` | ~13 % of the multi-word sentences held out for test (~7 % for dev); all their words occur in training | new sentences from known signs |
| `signer-1` … `signer-5` | one signer held out for test, the next for dev | unseen signers (mean and std reported) |

```bash
bash scripts/run_continuous.sh        # smoke test on synthetic data, then all splits (Linux/macOS)
python -m continuous.train --splits official --epochs 60      # or one split, any OS
python -m continuous.synthetic                                # the smoke test alone (CPU, ~1 min)
```

Put `Landmarks.zip` (or its extracted folder) in `data/uece/`. The training pauses on its own while the CPU is above
90 °C or the GPU above 83 °C (`--max-cpu-temp`, `--max-gpu-temp`), and uses 4 CPU threads (`--threads`).

**Results** (first run, 18 Dec 2026; RTX 3050 Ti laptop GPU, 100 epochs max, best dev checkpoint, test set):

| Split | WER greedy | WER beam | Sentence error | Phrase-list acc. | Single signs correct |
|---|---|---|---|---|---|
| `official` | 13.6 % | 13.3 % | 30.9 % | 83.0 % | 77.0 % |
| `signer-1` … `signer-5`, mean ± std | 16.2 ± 2.8 % | 16.1 % | 33.6 % | 80.7 % | 69.5 % |
| `unseen` | 55.1 % | 54.7 % | 94.6 % | 21.7 % | n/a |

Per signer, greedy WER is 13.6, 14.4, 14.2, 20.9 and 18.0 %, each from only three training signers.

- **New signers cost little.** The model loses about 2.6 WER points on a signer it has never seen. Pose and hand
  landmarks, normalised by shoulder width, carry over well between these five people.
- **New sentences are the real limit.** On sentences that are absent from training, though made of known words,
  WER rises to 55 % and only 5 % of the sentences come out right. Dev WER is at its best around epoch 15-35 and gets
  worse as the training loss keeps falling. With 132 sentences, each repeated about 30 times, the model learns each
  sentence as a whole, not its words. Data with more varied word orders, or a gloss-level language model, would be
  the next step.
- **Phrase-list decoding helps when the phrases are known.** Choosing among the 176 labels raises official sentence
  accuracy from 69 % (greedy) to 83 %. Beam search without a language model adds almost nothing over greedy.
- **What the errors look like.** The JSON keeps 15 evenly spaced test decodes per split (105 in all; 45 are wrong).
  On the splits with known sentences, most errors are a dropped word ("eu quero registrar de energia") or a
  confusion between short signs; *anterior*, *religar* and *página anterior* are mixed up for four of the five
  signers. Only 4 of the 45 differ in function words alone. On `unseen`, the model often writes a training sentence
  close to the right one: "eu quero pagar com o cartão de crédito" comes out as "oi eu quero alterar a forma
  pagamento para cartão de crédito".

Cost: about 1.64 M parameters and a peak of 240 MB of VRAM. The run took 2 h 56 min, and the heat guard paused it
322 times, for 2 h 3 min in total (70 % of the run). A first attempt with the default 90 °C CPU limit paused every
20-40 s and was restarted with 95 °C; the CPU still reached 100 °C, the GPU only 75 °C. The CPU is the bottleneck
here: augmentation and batching run there.

**Round 2.** The first round suggests the model memorises whole sentences, and that
part of the target is Portuguese grammar rather than signs. The second round tests both, in two stages:

1. **Stage 1, signs.** Optional **pseudo-gloss** targets (`--target gloss`): `continuous/gloss.py` drops the words
   Libras does not sign (articles, most prepositions, the copula) and reduces inflections to one lemma, so
   "eu quero pagar com o pix" becomes `EU QUERER PAGAR PIX` (166 words become 112 tokens). The table is a draft for
   signers to correct, and the order stays Portuguese. Against memorisation: **concatenation** of recordings into
   sequences that never occur (`--concat-prob`), **time masking** (`--time-mask`), and a **local context**
   (`--context conv`, about 60 frames, instead of the bidirectional GRU). Three `unseen` folds (`unseen3`) give a
   mean instead of one number. Augmentation now runs on the GPU, and PyTorch uses 2 CPU threads, to cut the heat.
2. **Stage 2, meaning or sentence** (`continuous/stage2.py`). Either the nearest known label and its **intent**
   (18 meanings such as *religar a energia* or *mudar o vencimento*): free and offline, but closed. Or a **language
   model** writes the sentence from the glosses, through any OpenAI-compatible API, including a free local model
   (Ollama). Or **`compose`** (`continuous/ufpb.py`) writes it with no neural network, from word counts over 98,878
   gloss-Portuguese pairs of the UFPB text corpora: free, offline and open-vocabulary, but rougher Portuguese.
   `--oracle` measures stage 2 alone, from perfect glosses.

**Results** (one run per experiment, one seed; `python -m continuous.compare`). The gloss model is scored on
pseudo-glosses and the others on words, so all outputs are converted to pseudo-glosses first. New sentences: mean of
three folds of 17 sentences. Known sentences: the official split.

| Experiment | Error, new sentences | Right, new | Copies among wrong, new | Error, known sentences |
|---|---|---|---|---|
| `base`: round 1 settings | 49.6 % | 6.4 % | 45 % | 11.8 % |
| `concat`: + joined recordings, time masks | 46.1 % | 8.8 % | 46 % | 10.1 % |
| `gloss`: `concat` + pseudo-gloss targets | **42.3 %** | 13.9 % | 41 % | **9.8 %** |
| `conv`: `concat` + local context, no GRU | 43.4 % | **16.1 %** | **32 %** | 30.4 % |

- Pseudo-glosses help on new sentences: −7.4 points against `base` (95 % interval −12.1 to −3.4, resampling
  sentences), at no cost on known ones. The raw numbers (54.8 % to 42.3 %) overstate it: 5 of those points are only the
  change of scale.
- `concat` alone is not clearly better (−3.5, interval −7.9 to +0.7) and does not reduce copying.
- `conv` cannot see a whole sentence at once. It copies known sentences less, but its error on known sentences is
  almost three times higher. This supports the memorisation reading: part of the low error on known sentences comes
  from recognising the whole sentence, not its signs.
- `gloss` and `conv` cannot be ranked with this data, and new sentences are still far from usable.
- Stage 2 `compose` on real `gloss` output gives 64.2 % WER in Portuguese on new sentences. `concat`, which writes
  Portuguese directly, gives 50.7 %. So the two-stage route is **not** better yet; the LLM backend is untested.

Stage 2 alone, with no GPU: with perfect glosses and the sentence itself removed from the menu (a sentence the
application does not know), the nearest other label has the right intent for 72 % of the 131 multi-word labels.
It also shows what is lost: *cartão de débito* comes back as *cartão de crédito*.

Stage 2 from perfect glosses, on the 131 multi-word labels (`results/continuous/stage2/`):

| Backend | WER | Content-word WER | Intent |
|---|---|---|---|
| `literal`: the glosses in lower case, no stage 2 | 48.1 % | 32.7 % | 67.9 % |
| `intent`: nearest other label (its own sentence removed) | 51.0 % | 44.6 % | 71.8 % |
| `compose`: UFPB word counts | **40.8 %** | **23.5 %** | **74.0 %** |

`compose` keeps specifics such as *débito*, and all 11 negations survive. Its Portuguese is still rough: *meu fatura*,
or `VER OUTRO SERVIÇO` as *vi outros serviços*. The UECE labels were removed from its training pairs and its one
setting was tuned on UFPB sentences only. These are pseudo-glosses made from the reference sentences and kept in
Portuguese order, so real recognised signs will score worse. The LLM backend has not been measured yet.

**Pilot: new sentences from isolated signs** (`continuous/avatars.py`; not used in training yet). It joins real
recordings of isolated signs, as points, into sentences nobody recorded, with a variable body, amplitude and speed
("avatars"). On 20 made-up sentences x 3 avatars from MINDS-Libras: hands no longer rest between signs, and the
length per sign follows 5,095 real UECE recordings (15.5 frames per extra sign). The isolated-sign model still
recognises every varied sign, but it was trained on those same recordings. The limit is variety: an avatar moves the
wrists by 0.07 shoulder widths, a second take by the same person by 0.14, another person by 0.33. So avatars add
sentences, not signers. In UECE, 45 signs exist in isolation, enough to build 14 of its 130 multi-sign sentences.
VLibras is not used: its terms allow accessibility translation only.

`continuous/diagnose.py` re-evaluates saved models and keeps every prediction. It reports error types, confusions,
WER per signer and sentence, and how often a wrong output is exactly another known sentence (memorisation). It
also reports how often each signer's hands go undetected.

```bash
bash scripts/run_continuous_round2.sh     # smoke test, first-round diagnostics, stage 2 oracle, 4 experiments
python -m continuous.stage2 --oracle --backend llm --model <name>                         # OPENAI_API_KEY set
python -m continuous.stage2 --oracle --backend llm --base-url http://localhost:11434/v1 --model <local model>

# compose: download both CSVs by hand (doi:10.17632/ryj88ckjww.2, doi:10.17632/v7gyc4fvrc.1) into data/ufpb_gloss/ as
# pt_br2libras_gloss.csv and libras_bilingual_dataset.csv (dataset.csv in the second download)
python -m continuous.ufpb prepare
python -m continuous.stage2 --oracle --backend compose
```

## Live demo in the browser

[`web/`](web/README.md) runs the modern pipeline on your webcam, on the device: nothing is uploaded. It has three
modes:

- **full translation**: the word plus the hand paths, as the 2015 prototype drew them;
- **background removal**: the 2026 segmenter side by side with the 2015 background subtraction, with the hands and their paths drawn over the cut-out;
- **hand tracking**.

Its features and GRU are checked against the Python ones, with the same predictions on test clips. Run it with
`python -m http.server 8766` from the repository root, then open <http://127.0.0.1:8766/web/>.

## How to run

Python 3.11–3.13, CPU only. A GPU is not needed (except to make `continuous/` fast; see
[Sentences](#sentences-continuous-recognition-experimental)).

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
continuous/uece.py         LIBRAS-EQT-UECE: annotation fetch + safe load, landmark index (folder or zip), features, splits
continuous/model.py        temporal conv + context layer (BiGRU, GRU or convolutions), CTC output
continuous/ctc.py          greedy, prefix beam and phrase-list decoding; WER
continuous/train.py        training (GPU augmentation, concatenation, time masking, mixed precision, heat guard), evaluation
continuous/gloss.py        draft pseudo-glosses and intents for the UECE labels; order-free nearest-label matching
continuous/diagnose.py     error analysis: types, confusions, copies of training sentences, per signer and sentence
continuous/stage2.py       glosses -> meaning (nearest label) or Portuguese sentence (any OpenAI-compatible LLM, or compose)
continuous/compare.py      round-2 experiments on one scale (pseudo-glosses), with intervals
continuous/avatars.py      pilot: new sentences from isolated-sign landmarks, varied body and movement, and a video of them
continuous/ufpb.py         UFPB gloss-Portuguese text pairs: cleaning, gloss table check, the free `compose` backend
continuous/synthetic.py    smoke test on a synthetic dataset in the UECE layout
web/                       live browser demo (MediaPipe JS + the GRU in plain JavaScript), static files
scripts/                   run_continuous.sh and run_continuous_round2.sh (continuous/), dataset fetch, webcam recorder,
                           latency benchmark, comparison table,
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
- LIBRAS-EQT-UECE: J. Moraes, E. Moreira, I. Uchoa, A. Nascimento, I. Ferreira, C. Dias et al. (UECE),
  *LIBRAS-EQT-UECE: A Dataset for Isolated and Continuous Brazilian Sign Language Recognition and Translation*,
  Zenodo, doi:10.5281/zenodo.21398895 (2026). CC BY-NC 4.0.
- UFPB gloss-Portuguese text (CC BY-SA 4.0; not included here, normalised locally by `continuous/ufpb.py`):
  M. Lima, D. França, D. Silva, D. Albuquerque, D. Lacerda, R. Costa, G. Souza Filho, T. Araújo, *pt-br2libras-gloss*,
  Mendeley Data v2, doi:10.17632/ryj88ckjww.2 (2025); D. Silva, M. Lima, S. Moreira, V. Campos, R. Costa,
  D. Albuquerque, D. França, D. Lacerda, R. Costa, T. Araújo, *libras_bilingual_dataset*, Mendeley Data v1,
  doi:10.17632/v7gyc4fvrc.1 (2025).
- CTC: A. Graves, S. Fernández, F. Gomez, J. Schmidhuber (ICML 2006).
- MediaPipe (Google, Apache-2.0).
- 2015 advisor: Prof. William Robson Schwartz (DCC/UFMG).

Licence: Apache-2.0 for the code in this repository, except `original_cpp/handtld_batch.cpp`, which links motld and
is GPL-3.0-or-later. Datasets keep their own licences.
