# What video foundation models and VLMs would change

`modern/` is deliberately small: off-the-shelf landmark detectors plus a GRU trained from scratch on 200 clips.
That is what fits a laptop and a 250-video dataset. Larger pretrained models would change the picture in four ways.

**1. Features instead of keypoints.**
Self-supervised video encoders (VideoMAE / VideoMAE V2, V-JEPA, InternVideo2) produce clip embeddings that already
encode hand shape, motion and facial expression. Facial expression is grammatical in Libras, and both the 2015
pipeline and `modern/` throw it away. A linear probe or a small head on frozen embeddings usually beats hand-crafted or
landmark features when there are few labelled clips. The costs are a GPU for feature extraction and the loss of
real-time CPU inference.

**2. Sign-language pretraining is what matters.**
General video models are not trained on signing. The gains come from models pretrained or fine-tuned on large
sign-language corpora, such as pose-based encoders trained across sign languages, or the isolated-sign models from the
Kaggle ASL competitions. Libras-specific data is still scarce (MINDS-Libras, V-LIBRASIL, LIBRAS-UFOP, Libras-Corpus),
so a cross-lingual pretrained model fine-tuned on a few hundred Libras clips is the realistic route.

**3. VLMs: zero-shot is not there yet.**
Multimodal LLMs (GPT-4o / Gemini / Claude-class models with video input) can describe what the hands do. In published
evaluations, though, they are unreliable at naming isolated signs, and worse for Libras than for ASL. Where they help:
- generating and checking labels, and describing errors ("the dominant hand moves upward, not sideways");
- turning a sequence of recognised glosses into fluent Portuguese, which is the step from *word recognition*,
  the scope of this project, to *translation*;
- explaining the result to a learner.
They do not replace a trained recogniser for the recognition step itself.

**4. The problem moves from words to sentences.**
With a strong encoder, the natural next step is continuous sign-language recognition or translation: CTC or seq2seq
over unsegmented video, with no SPACE key to mark where a sign starts. That needs sentence-level Libras data, which is
the real bottleneck. It is not a modelling problem.

**What would not change:** the evaluation discipline. Split by signer, report per-fold variance, and keep the test
signers out of every tuning decision. Bigger models make leakage easier to miss, not harder.
