# CrisisMMD: text, image and multimodal disaster classification

[![tests](https://github.com/A-makarim/comp0220-crisismmd/actions/workflows/tests.yml/badge.svg)](https://github.com/A-makarim/comp0220-crisismmd/actions/workflows/tests.yml)

COMP0220 Deep Learning for Robotics and AI coursework (UCL, 2026/27).

We compare text-only, image-only and late-fusion classifiers on the official
agreed-label splits of [CrisisMMD v2.0](https://arxiv.org/abs/1805.00713)
(Alam et al., 2018):

| Task | Classes | Train / Val / Test |
|---|---|---|
| A: Informativeness | informative, not_informative | 9,601 / 1,573 / 1,534 |
| B: Humanitarian | affected individuals, infrastructure and utility damage, not humanitarian, other relevant information, rescue/volunteering/donation | 6,126 / 998 / 955 |

Images are encoded once with a frozen ImageNet-pretrained ResNet18 (512-d cached
features). Text uses 128-d embeddings trained from scratch with a TextCNN or a
one-layer BiLSTM (both 300-d). Fusion concatenates the two representations and
applies the same small MLP head used by the unimodal models.

## Results

All numbers are test-set means over seeds 0, 1 and 2 (± sample standard deviation).
Models were selected on validation macro-F1; the test split was only used for final runs.

### Part A: informative vs not informative

| Model | Macro-F1 | Accuracy | Informative P / R | Trainable params |
|---|---|---|---|---|
| Majority class | 0.402 | 0.671 | 0.671 / 1.000 | 0 |
| Text, TextCNN | 0.804 ± 0.005 | 0.829 | 0.863 / 0.886 | 1.04 M |
| Text, BiLSTM | 0.797 ± 0.007 | 0.824 | 0.858 / 0.884 | 1.22 M |
| Image (ResNet18 features) | 0.787 ± 0.001 | 0.823 | 0.835 / 0.917 | 0.13 M |
| **Fusion, TextCNN** | **0.866 ± 0.002** | **0.882** | **0.908 / 0.917** | 1.17 M |
| Fusion, BiLSTM (encoder swap) | 0.860 ± 0.005 | 0.877 | 0.905 / 0.913 | 1.35 M |

### Part B: five humanitarian classes

| Model | Macro-F1 | Weighted-F1 | Accuracy | affected_individuals correct (of 9) |
|---|---|---|---|---|
| Majority class | 0.138 | 0.365 | 0.528 | 0 |
| Text, TextCNN | 0.555 ± 0.045 | 0.729 | 0.734 | 2, 0, 0 |
| Image | 0.598 ± 0.002 | 0.773 | 0.778 | 0, 0, 0 |
| Fusion, cross-entropy | 0.682 ± 0.051 | 0.833 | 0.837 | 0, 0, 3 |
| **Fusion, class-weighted loss** | **0.734 ± 0.007** | 0.830 | 0.829 | **4, 4, 4** |

### Significance

Paired bootstrap over test examples (seed-averaged macro-F1 difference, 95% CI) and an
exact McNemar test per seed (`python scripts/significance.py`, tables in
`results/tables/significance.md` and `per_event_gaps.csv`):

* fusion beats text and image alone in both tasks (all intervals above zero);
* TextCNN vs BiLSTM is not significant, either alone or inside the fusion model;
* class weighting in Part B raises macro-F1 by 0.052 (CI +0.004 to +0.093), but almost all
  of it comes from `affected_individuals` (nine test examples): the other four classes change
  by 0.001, and the gain does not survive Holm's correction for the eight comparisons. The predictions still
  move: 18 more of 126 rescue tweets are found and 39 fewer of 504 not-humanitarian ones
  (`weighting_shift_B.csv`).

### Part C1: missing modalities (task A splits)

| Variant | Complete | 25% / 50% text missing | 25% / 50% images missing |
|---|---|---|---|
| Simple fusion (with indicators) | 0.863 | 0.845 / 0.825 | 0.842 / 0.822 |
| Simple fusion, no indicators (control) | 0.862 | 0.844 / 0.823 | 0.841 / 0.825 |
| Modality dropout (p = 0.15) + indicators | 0.862 | 0.851 / 0.824 | 0.845 / 0.830 |
| Modality dropout, no indicators (ablation) | 0.864 | 0.854 / 0.824 | 0.848 / 0.834 |

On the examples that actually lost a modality (`results/tables/affected_only_C.csv`,
`significance_C.csv`), average macro-F1:

* dropout with indicators against the baseline, the stated hypothesis: +1.1 points, 95% CI
  -0.2 to +2.5, not significant;
* dropout without indicators against the control: +1.5 points, CI +0.4 to +2.6 (the control was
  added after seeing the first results). The two gains do not differ significantly (+0.4 points,
  CI -0.7 to +1.5), so this does not show that indicators cancel the benefit;
* using the single-modality model of the remaining input scores the same as the best dropout
  model (0.800).

### Further analyses

* Per event (`results/tables/per_event.csv`, `results/figures/per_event.png`): the
  better single modality depends on the disaster. Images beat text on the California
  wildfires (+0.18) and the Mexico earthquake (+0.10), text beats images on Hurricane Maria
  and the Sri Lanka floods. Fusion is never significantly worse than the better single
  model; predicting each event's training majority already scores 0.53 macro-F1 (Part A).
* Keyword shortcut (`results/tables/shortcut_summary.md`): all training tweets with
  *mora* come from the Sri Lanka floods (Cyclone Mora) and 87% are not informative.
  Appending the word to correctly classified informative tweets from other events flips
  18% of them for the TextCNN and the CNN fusion model, against 0.2% for 20
  neutral control words and 1-2% for seven other, rarer words typical of not-informative tweets.
* Calibration (`results/tables/calibration_summary.md`): text models are
  overconfident, image models slightly underconfident; fusion has the lowest error in Part A;
  temperature scaling fitted on validation cuts the test ECE of every model by 31 to 57%.
* Sensitivity (`results/tables/sensitivity.csv`, validation only): changing the layer sizes,
  learning rate, dropout or vocabulary cut-off one at a time never improves the Part A
  fusion model by more than 0.005. In Part B, class weights (0.709) and a weighted
  sampler (0.699) both beat plain cross-entropy (0.662).

* Simpler alternatives (`results/tables/robustness.csv`): averaging the text and image
  probabilities gives 0.857 in Part A (fusion 0.866) and 0.635 in Part B (fusion 0.682).
  Near-copies of training images in the test split do not change the results.

### Environmental impact

79 logged runs used 19.74 Wh measured with CodeCarbon (4.29 gCO2e, range 2.4-5.9 g), plus an
estimated upper bound of 7.6 Wh of start-up overhead outside the measured windows.
Development was the largest stage (39%), mostly the sensitivity check; final training was 24%.
Repeating the whole pipeline once to verify it used another 11.59 Wh, and the CPU/GPU check 12.07 Wh.

Figures: [`results/figures/`](results/figures/); tables: [`results/tables/`](results/tables/).

## Data, models and licences

* CrisisMMD v2.0 (Alam, Ofli and Imran, ICWSM 2018), released under
  [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Images come from
  the Hugging Face release [`QCRI/CrisisMMD`](https://huggingface.co/datasets/QCRI/CrisisMMD)
  at revision `10a5626`; the official agreed-label split files come from the mirror
  [`surajjunni/crisisMMD`](https://github.com/surajjunni/crisisMMD) at commit `6c7adaf`,
  checked by SHA-256 (`scripts/download_data.py`). The raw image archive and split files are
  not redistributed here; the scripts download them. The repository does contain short excerpts
  (tweet texts in the error tables, example images in figures) and the extracted image features,
  which stay under the same licence.
* ResNet18 ImageNet weights (`IMAGENET1K_V1`) and preprocessing from
  [torchvision](https://github.com/pytorch/vision) (BSD-3-Clause), used frozen.
* CodeCarbon ([mlco2/codecarbon](https://github.com/mlco2/codecarbon), MIT) for energy
  and emissions.
* The TextCNN (Kim, 2014), BiLSTM (Hochreiter and Schmidhuber, 1997) and modality dropout
  (Neverova et al., 2016) follow the cited papers (`src/crisismmd/models.py`).

Full references are in the report (`report/references.bib`).

## Setup

Tested with Python 3.10 and PyTorch 2.11 (CUDA 12.8) on Windows 11, on a laptop with an
NVIDIA RTX 4050 (6 GB), an Intel Core i5-13500HX and 46 GB RAM. The shell scripts
need bash (Git Bash on Windows); set `PYTHON` if `python` is not the right interpreter.

```bash
# 1. PyTorch: pick the command for your platform from https://pytorch.org
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or .../whl/cpu
# 2. Everything else, plus this package in editable mode
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` gives minimum versions; `requirements-lock.txt` pins the exact versions
used for every run in `results/`.

## Reproducing the results

One command checks the results without touching the committed `results/`:

```bash
bash scripts/reproduce.sh quick   # 1-4 min on a CPU: rebuilds 13 result tables from the saved
                                  # run log and test predictions, then compares
bash scripts/reproduce.sh train   # re-trains every final configuration from the image features in
                                  # cache/, no image download, then compares
bash scripts/reproduce.sh full    # downloads the data, re-trains every final configuration
                                  # (~20 min on an RTX 4050), re-runs all analyses, then compares
```

Quick mode rebuilds the summary tables of Parts A, B and C, the per-class and
affected-individuals tables, the significance tests, the per-event scores, the calibration
table, the sensitivity table and the robustness checks. The mora counterfactual test and the case-study figure need every
checkpoint or the raw images: `train` reruns the first and `full` both.

All modes write to `results_repro/` (set `OUT` to change it; the script refuses to overwrite a
directory it did not create) and end with
`scripts/compare_results.py`, which matches the new tables against the committed ones
and lists any value that differs by more than the tolerance (0.0005 for `quick`, 0.02
for the other two, since GPU kernels can differ between machines). On our laptop the `full` mode
re-trained 43 runs in 19 minutes (11.6 Wh, logged in
`results/runs/verification_runs.csv`) and reproduced all nine tables compared
exactly: the predictions are bit-identical.

Expect this only on the same GPU. Re-training on the CPU of a second laptop gave mean test macro-F1
within 0.009 of ours in Parts A and B, but 7 of 13 tables had a value more than 0.02 away, so
`train` ends with "some values differ or are missing" there. `scripts/device_check.py` traces this to rounding:
between GPU and CPU, 55 and 84 of 998 validation predictions change (two seeds), and none do in
double precision (`results/tables/device_check.csv`).

Any script can be
pointed at another output directory with `CRISISMMD_RESULTS` and `CRISISMMD_CHECKPOINTS`,
so re-run experiments are never mixed with the committed run log.

The individual steps are:

```bash
python scripts/download_data.py            # official splits (SHA-256 checked) + 12,708 images, ~1.4 GB, resumable
python scripts/extract_image_features.py   # frozen ResNet18 features -> cache/ (77 s on an RTX 4050)
bash scripts/run_part_a.sh                 # Part A: 16 runs + summary
FUSION=fusion_cnn bash scripts/run_part_b.sh   # Part B: 13 runs + summary
bash scripts/run_part_c.sh                 # Part C1: 3 tuning + 12 final runs
bash scripts/run_sensitivity.sh            # fixed settings, one change at a time: 27 runs, validation only
python scripts/fusion_case_study.py --task A
python scripts/part_b_analysis.py
python scripts/part_c_analysis.py
python scripts/environmental_report.py
python scripts/significance.py           # bootstrap + McNemar on saved test predictions (~30 s CPU)
python scripts/per_event_analysis.py     # per-event scores + bootstrap CIs (~1 min CPU)
python scripts/robustness_checks.py      # simpler alternatives, near-duplicate images (~30 s CPU)
python scripts/shortcut_test.py          # counterfactual test of the mora shortcut (~2 min GPU)
python scripts/calibration_analysis.py   # ECE, temperature scaling, reliability diagrams (~10 s CPU)
python scripts/device_check.py           # CPU against GPU training: rebuilds the table from the saved runs
pytest                                     # unit tests
```

A single configuration can be run directly, for example:

```bash
python scripts/run_experiment.py --task A --model fusion_cnn --seeds 0 1 2 --run-type final
python scripts/run_experiment.py --task B --model fusion_cnn --class-weights --seeds 0 1 2 --run-type final
# CPU-friendly smoke test: 10% of the training data, 2 epochs, test split untouched
python scripts/run_experiment.py --task A --model text_cnn --run-type debug --fraction 0.1 --max-epochs 2
```

All runs use Adam (lr 1e-3), batch size 64, at most 20 epochs and early stopping
on validation macro-F1 with patience 3; final comparisons use seeds 0, 1 and 2.
The test split is only evaluated for `--run-type final`. Everything also runs on a CPU: one
fusion run takes 76 s there against 11 s on the GPU, with the cached image features.

## Outputs

| Path | Content |
|---|---|
| `results/runs/runs.csv` | every run (debug, exploratory, final, failed) with runtime, energy (kWh) and emissions (kgCO2e) |
| `results/runs/<id>/` | config, learning curve and metrics of each run |
| `results/predictions/<id>_{dev,test}.csv` | per-example class probabilities |
| `results/tables/` | experiment summary, seed-averaged tables, per-class and case-study tables |
| `results/figures/` | confusion matrices (median-validation seed), learning curves, analysis figures |

Checkpoints of every run are written to `checkpoints/` (git-ignored). The selected
checkpoint for each compulsory task (the median-validation seed) is committed:

| Task | File | Run | Test macro-F1 |
|---|---|---|---|
| A | `results/checkpoints/task_A_fusion_cnn.pt` | R015 | 0.865 |
| B | `results/checkpoints/task_B_fusion_cnn_weighted.pt` | R031 | 0.729 |

```bash
python scripts/evaluate_checkpoint.py results/checkpoints/task_A_fusion_cnn.pt
```

## Repository layout

```
src/crisismmd/   data, text, features, models, train, metrics, runlog
scripts/         download, feature extraction, experiments, analysis
results/         run log, tables, figures, predictions
tests/           unit tests (pytest)
cache/           ResNet18 image features used by every experiment
data/            dataset (git-ignored, see data/README.md)
```

## Data provenance

See [data/README.md](data/README.md). In short: the CrisisNLP download site is
offline, so images come from the Hugging Face mirror (`QCRI/CrisisMMD`, pinned
revision) and the official agreed-label TSVs from a pinned GitHub mirror, which
we verified against the Hugging Face annotations.

## References

1. F. Alam, F. Ofli, M. Imran. CrisisMMD: Multimodal Twitter Datasets from Natural Disasters. ICWSM 2018.
2. F. Ofli, F. Alam, M. Imran. Analysis of Social Media Data using Multimodal Deep Learning for Disaster Response. ISCRAM 2020.
3. K. He et al. Deep Residual Learning for Image Recognition. CVPR 2016 (torchvision `ResNet18_Weights.IMAGENET1K_V1`).
4. Y. Kim. Convolutional Neural Networks for Sentence Classification. EMNLP 2014.
5. CodeCarbon (energy tracking), https://github.com/mlco2/codecarbon

## Team

Abdul Azeem Makarim, Omar Jawaid
