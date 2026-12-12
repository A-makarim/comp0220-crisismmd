# CrisisMMD: text, image and multimodal disaster classification

COMP0220 Deep Learning for Robotics and AI coursework (UCL, 2026/27).

We compare text-only, image-only and fused models on the
[CrisisMMD v2.0](https://crisisnlp.qcri.org/crisismmd) dataset for two tasks:

| Task | Labels | Train / Val / Test |
|---|---|---|
| A: Informativeness | informative, not_informative | 9,601 / 1,573 / 1,534 |
| B: Humanitarian | 5 categories | 6,126 / 998 / 955 |

Images are encoded once with a frozen ImageNet-pretrained ResNet18 (512-d
cached features). Text uses 128-d embeddings with a TextCNN or one-layer
BiLSTM. Fusion concatenates both representations and applies a small MLP.

> Work in progress. Setup, commands and results are added as each part lands.

## Repository layout

```
src/crisismmd/   library code (data, vocabulary, models, training, metrics, run log)
scripts/         command-line entry points (feature extraction, experiments, reports)
configs/         experiment configurations
results/         run log, summary tables and figures (per-example predictions are regenerated)
report/          report figures and sources
tests/           unit tests
data/, cache/    dataset and cached features (git-ignored)
```

## Team

- Abdul Azeem Makarim
- Omar Jawaid
