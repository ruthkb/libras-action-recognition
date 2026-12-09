# Comparison on `minds`

250 videos, 10 classes: acontecer, aluno, amarelo, america, aproveitar, bala, banco, banheiro, barulho, cinco.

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

¹ The 2015 split is not documented as random or by person (METHOD.md). The two protocols are run here so
both readings can be compared. **The 2015 numbers are not comparable with these: different signers, words,
cameras and backgrounds.**

Latency machine: Intel64 Family 6 Model 186 Stepping 2, GenuineIntel (16 logical CPUs), CPU only; 6 videos, 807 frames.
