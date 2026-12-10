# original_cpp: the 2015 C++ code, rebuilt to run on video files

`handtld_batch.cpp` is the author's 2015 `handtld.cpp` (steps 1–5: background subtraction, arm and hand boxes,
motld tracking, trajectory image), with only the changes needed to run it in batch. Each change is marked
`BATCH:` in the source.

It links against **motld** (Multi-Object TLD, C. Lutz and T. Engesser, 2012, **GPLv3**), including the author's
2015 change to `MultiObjectTLD::getDebugImage`. That change keeps only boxes at least 140 px wide, from objects
with index > 2, in one shared trajectory.

## Licence

Because it links motld, `handtld_batch.cpp` is **GPL-3.0-or-later**. The rest of this repository is Apache-2.0.
**motld is not included here.** The copy used in 2015, with the author's change, is in her own Drive archive; the
unmodified upstream release was published by the University of Freiburg.

## Build and run

Put the motld headers (`MultiObjectTLD.h`, `LKTracker.h`, `FernFilter.h`, `NNClassifier.h`, `Matrix.h`, `Utils.h`,
`Histogram.h`, `Trajectory.h`) in a `motld/` folder next to the Dockerfile, then:

```bash
docker build -t handtld2015 .
python scripts/run_motld.py --jobs 6          # from the repo root: all MINDS-Libras videos, then HOG + SVM
```

Ubuntu 18.04 is used because its OpenCV 3.2 still has the C API (`cv.h`, `IplImage`) that motld and the 2015
code depend on.
