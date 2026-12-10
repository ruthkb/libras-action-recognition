# METHOD — the 2015 pipeline, as recovered

**Work:** *Reconhecimento de ações aplicado à tradução da Língua Brasileira de Sinais (LIBRAS)*
(Action recognition applied to translating Brazilian Sign Language).
Final-year undergraduate project (TCC), Computer Science, UFMG, 2015.
Author: Ruth Keglevich de Buzin. Advisor: Prof. William Robson Schwartz.

The final code and the self-recorded video dataset were lost when a computer was formatted.
This document rebuilds the method from what survived. Every statement below is tagged with its source,
and anything the sources do not say is marked **[assumption]**.

## Sources that survived

| Tag | Source | What it holds |
|---|---|---|
| **[P]** | *Apresentação Parcial* (slides, Oct 2015) | Original plan: 50 words, robustness to complex backgrounds, finger tracking |
| **[F]** | *Apresentação Final* (slides, Dec 2015) | Final pipeline in 6 steps, training set-up, 5-fold results |
| **[M]** | *Monografia* poster/slides (Dec 2015) | Same pipeline with more detail, SVM kernel, references, output examples |
| **[T]** | Spreadsheets *testes 25* and *testes 12* | Per-fold confusion matrices |
| **[C]** | `exp/handtld.cpp` + `Makefile` (19 Nov 2015) | A development snapshot of the detection + tracking + trajectory stage, in C++ |
| **[D]** | Folder names and files in the Drive folder *Monografia* | Trajectory images (`data/train`, `data/valid`, `result/<fold>`), a few videos |

The written monograph itself was not found in Drive. The C++ snapshot **[C]** covers steps 1–5 only.
No HOG/SVM training code survived. It also predates the final results by ten days, and it reads from a webcam
(`cap.open(0)`) rather than from files, so the final version must have differed in details.

## Goal

- **[F][M]** A prototype that translates **10 dynamic LIBRAS words** in real time.
- **[P]** The October plan was **50 words** and robustness to complex backgrounds. It was cut to 10 for the final version.
- **Input [F][M]:** video files or live recordings.
- **Output [M]:** the video played back with the **trajectory of the hands drawn over it** and the **word written in Portuguese**.

## Pipeline

### 1. Background subtraction [F][M][C]
- OpenCV `createBackgroundSubtractorMOG2(history=500, varThreshold=16, detectShadows=false)` **[C]**.
- The model learns from the **first 50 frames** (learning rate `-1`, automatic). After that it is frozen (learning rate `0`) **[C]**.
  The signer is expected to stand still, or be out of frame, at the start.
- The foreground image is the original colour frame masked by the foreground mask **[C]**.

### 2. Arms: the regions with the most motion [F][M][C]
- Foreground to greyscale, then one `erode` and one `dilate` with the default 3×3 kernel **[C]**.
- `findContours(RETR_TREE, CHAIN_APPROX_SIMPLE)`. Contours with an area under **5000 px²** are ignored **[C]**.
- For each remaining contour: convex hull and **minimum-area rotated rectangle** (`minAreaRect`). This rectangle is "the arm" **[C]**.
- The arm is accepted only when its bounding rectangle lies fully inside the frame (x > 1) and the
  sum of foreground intensities inside it exceeds **140 000** **[C]**.

### 3. Hands at the rectangle extremities; left vs right by angle [F][M][C]
- The hand is placed at an **extremity of the arm rectangle** **[F][M]**.
- Left and right are told apart by the **orientation of the rectangle** **[F][M]**. The code does this by comparing
  the lengths of two adjacent sides of the rotated rectangle (`points[0]→points[1]` against `points[0]→points[3]`).
  That is equivalent to asking whether the long axis leans one way or the other **[C]**:
  - long side `0→1` ⇒ **left hand**: a 200×200 box at the top-left of the arm's bounding rectangle;
  - otherwise ⇒ **right hand**: the same box shifted right by `0.63 × w` **[C]**.
- Display colours: right hand **blue**, left hand **green** **[F][M]**.
- The image scale behind these constants is **1280×720**. The camera was asked for 1200×720 **[C]**, and the
  trajectory images in Drive are 1280×720 **[D]**.

### 4. Tracking both hands with TLD [F][M][C]
- **TLD**, Tracking-Learning-Detection (Kalal, Mikolajczyk & Matas). One tracking box per hand **[M]**.
- Implementation: **`motld`**, a multi-object TLD library (Lutz & Engesser, 2012, GPLv3) **[C]**.
  It runs on the *foreground* image, not the raw frame. It uses `useColor=false`, online learning enabled, and default settings
  (15×15 patches, 8 ferns, minimum box 24 px) **[C]**.
- A hand box is (re)initialised from step 3 only when the tracker has lost it (`STATUS_LOST`) **[C]**.

### 5. Trajectory drawing [F][M][C]
- The centres of the tracked boxes are joined by line segments **2 px** thick. The last **200** points are kept **[C]**
  (`Trajectory.init(200)`, from OpenTLD's `Trajectory.h`).
- **The author modified `motld`'s `getDebugImage`**, which feeds the trajectory **[C]**. A box centre is added only when
  the tracked box is **at least 140 px wide** and the object index is **> 2**. All objects feed **one** shared
  trajectory, and frames without a defined box add a gap. In effect this filters out TLD's small, low-confidence
  re-detections before they reach the trajectory image.
- The trajectory is drawn over the output video, which also gets the convex hull and the hand contours **[F][M]**.
- It is also saved as a separate **trajectory image**. Two formats survive **[D]**:
  - `data/train/*.jpg`: white lines on a black 1280×720 canvas, as `handtld.cpp` draws them;
  - `result/<class>/<NN>.png`: **the 250 images the final classifier used**, 10 classes × 25. These are **256×256, dark
    lines on a white background**, with the second hand drawn in **grey**. They are smooth and consistent within a
    class. The step that turned the raw trajectory into this form did not survive.

### 6. Features: HOG on the trajectory image [F][M]
- **HOG** descriptor (Dalal & Triggs, 2005) computed **on the trajectory image** **[F][M]**.
- HOG parameters (window, cell, block, bins) and any resizing before HOG are **not recorded**.
  **[assumption]** This reconstruction resizes to 160×90 and uses 9 bins, 8×8-pixel cells and 2×2-cell blocks.

### 7. Classifier: SVM with an RBF kernel [F][M]
- **SVM** (Cortes & Vapnik, 1995) with a **radial basis function (RBF) kernel** **[M]**.
- `C` and `γ` are **not recorded**. **[assumption]** This reconstruction grid-searches them inside each training fold.

## Dataset (lost)

| | Value | Source |
|---|---|---|
| Distinct people | **5**: the author, three volunteers, and videos taken from the public YouTube channel of a Libras teacher | [F][M] |
| Classes (words) | **10** | [F][M] |
| Samples per class | **25** (so 5 per person) | [F][M] |
| Total | **250** videos | [F][M] |
| Background | Mostly controlled (plain wall). A few low-resolution examples had complex backgrounds | [M][P] |

The October plan **[P]** was 250 controlled videos (5 people × 50 words × 1) and 300 complex-background videos.
By then 150 + 50 had been recorded.

### Vocabulary

Five of the ten words are named in the output examples **[M]**:

| Word (pt-BR) | English |
|---|---|
| saudade | longing / missing someone |
| família | family |
| feliz | happy |
| domingo | Sunday |
| oi | hi |

The other five are **not named** in any surviving source. The edited videos in Drive (`libras_edit/p2_01.mp4` … `p5_49.mp4`) **[D]**
use numeric word ids from the 50-word list: 01, 02, 09, 11, 16, 18, 23, 28, 32, 33, 34, 46, 48, 49, plus `oi`.
The id-to-word mapping did not survive. Ruth may remember it.

## Evaluation protocol and results

- **5-fold cross-validation** on the 250 samples: each fold trains on 200 and validates on 50 (5 per class) **[M][T]**.
- The sources do not say whether the folds were split by person or at random. With 5 people × 5 samples per class,
  a split by person would also give exactly 5 per class per fold.

| Fold | Correct / 50 | Accuracy | Source |
|---|---|---|---|
| 1 | 45 | 90 % | [F][M][T] |
| 2 | 43 | 86 % | |
| 3 | 43 | 86 % | |
| 4 | 43 | 86 % | |
| 5 | 49 | 98 % | |
| **Mean** | | **89.2 %** | [F][M] |

The `total` sheet in **[T]** adds the five matrices up to 222/250 = 88.8 %. The fold sheets add up to 223, i.e. 89.2 %;
the one-sample difference is a spreadsheet slip. Pooled per-class recall from the `total` sheet
(class numbers, since the word names are not in the sheet):

| Class | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Correct / 25 | 24 | 22 | 22 | 25 | 25 | 21 | 22 | 20 | 23 | 18 |

An earlier run (*testes 12*, two folds of 20 samples) scored 14/20 and 15/20.

### Check: the rebuilt HOG + SVM on the real 2015 trajectory images

`scripts/eval_2015_trajectories.py` runs steps 6–7 of this repository on the 250 surviving `result/` images:

| Features | Random 5-fold | 5-fold by take blocks (01–05, 06–10, …) |
|---|---|---|
| Rebuild's HOG (`original/train_eval.py`) | **85.6 %** | 81.2 % |
| OpenCV default `HOGDescriptor` | 85.2 % | 84.4 % |
| *2015 reported* | *89.2 %* | |

So the classifier half is close to the original.

### Check: the original C++ code (handtld + motld) on MINDS-Libras

`original_cpp/` compiles the author's 2015 `handtld.cpp` against motld, including her `getDebugImage` filter, in
Ubuntu 18.04 / OpenCV 3.2, and runs it on video files (`scripts/run_motld.py`). On the 250 MINDS-Libras videos:

- 15 runs did not finish (out of memory or hours without ending). New trackers are added on every frame while
  object 0 is lost, and they are never removed. Eight of these runs are *barulho*, five *banheiro*.
- **157 of the 235 trajectories are empty.** Signer-independent accuracy is **9.6 %**, which is chance
  (`results/original_cpp_minds.json`).

The likely main cause is protocol, not code. The 2015 program learns the background from the first 50 frames and
then freezes it, so it assumes an **empty scene** at the start. In MINDS-Libras, and in the surviving 2015 `.avi`
files, which are output recordings, the person is already in frame. The person then becomes "background" and almost
nothing reaches the tracker. The other constants (contour ≥ 5000 px, ROI mass > 140000, 200 px boxes, width ≥ 140)
were also tuned to the 2015 camera and distance. The drop on MINDS-Libras comes from steps 1–5 (tracking and the
trajectory image) and from the data, not from HOG + SVM.

## What was tried and dropped

- **Haar cascades for hand detection** (`haar2/`, 14 Nov 2015 **[D]**). The folder holds hand, fist and face cascades.
  The October slides **[P]** list false positives on the face and other skin as the problem. It was replaced by the
  motion-based arm detection of step 2.
- **Finger tracking** and one trajectory per finger **[P]**. The final version tracks only the two hands.

## Quirks of the surviving C++, and what `original/` does with them

| In `handtld.cpp` (19 Nov 2015) | In `original/pipeline.py` |
|---|---|
| Re-initialisation checks only `getStatus(0)`, the first tracked object, and `addObject` appends new objects | One tracker per hand, re-initialised when *that* hand is lost. This follows the poster: "um box de rastreamento para cada mão" |
| The right-hand shift `x + 0.63·w` uses the *previous* box width (`w` = 200 after the first detection, 0 before it) | Kept as written |
| `Amount()` reads the greyscale ROI as if it had 3 channels | Sums the greyscale ROI |
| `motld` multi-object TLD (C++, GPLv3), at full resolution | OpenCV contrib `cv2.legacy.TrackerTLD`, one per hand. It runs at half resolution because it costs ~0.7 s per hand per frame at 1280×720; boxes are scaled back |
| Input from the webcam (`cap.open(0)`) | Video files, resized to 1280×720; the webcam works through `translate.py 0` |
| Trajectory points only from boxes ≥ 140 px wide, objects with index > 2, one shared trajectory (modified `getDebugImage`) | **Not reproduced in the first run (2026-12-09).** Every tracked centre was added, and each hand had its own line. This was missed when reading the source and is the main suspect for the low accuracy |

## References (as cited in [M])

1. LIBRAS — Língua Brasileira de Sinais. www.libras.org.br
2. Z. Kalal, K. Mikolajczyk, J. Matas. Tracking-Learning-Detection. *IEEE TPAMI*, 2010/2012.
3. C. Cortes, V. Vapnik. Support-vector networks. *Machine Learning* 20:273–297, 1995.
4. N. Dalal, B. Triggs. Histograms of oriented gradients for human detection. *CVPR* 2005, vol. 1, pp. 886–893.
