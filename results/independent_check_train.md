# Independent check: `bash scripts/reproduce.sh train`

Same laptop as the quick check (HP Victus 15-fb2xxx, AMD Ryzen 7 8845HS, 15.3 GB RAM,
an NVIDIA RTX 4060 Laptop GPU that was not used, Windows 11, Git Bash). Python 3.13.2, PyTorch 2.16.0 CPU build, fresh virtual
environment set up with the README "Setup" steps. The README results were made on a GPU
with Python 3.10 and PyTorch 2.11.

## Time

25 min 32 s from start to finish (45 runs, 19.8 min of training time by the run log). The
README says `full` mode takes about 20 minutes on an RTX 4050 and does not give a time for
`train` mode on a CPU.

## Result

The script finished all training and every analysis step, but the final comparison failed
(exit code 1). Last lines of output:

```
=== comparison with the committed results (tolerance 0.02)
table                        max |diff|  status
summary_A.csv                    0.0093  ok
summary_B.csv                    0.0263  DIFFERS at fusion_cnn_weighted / val_macro_f1_mean: 0.7086 vs 0.6823
summary_C.csv                    0.0099  ok
per_class_B.csv                  0.2500  DIFFERS at ('text_cnn', 'affected_individuals') / precision_mean: 0.0833 vs 0.3333
affected_individuals_B.csv       4.0000  DIFFERS at fusion_cnn / seed_1: 0.0000 vs 4.0000
weighting_shift_B.csv           31.0000  DIFFERS at ('not_humanitarian', np.int64(2)) / correct_weighted: 400.0000 vs 369.0000
significance.csv                 0.0162  ok
significance_C.csv               0.0250  DIFFERS at ('dropout_no_indicators - baseline', 'image_50') / ci95_high: 0.0391 vs 0.0141
per_event.csv                    0.1241  DIFFERS at ('B', 'iraq_iran_earthquake') / fusion_cnn_weighted_mean: 0.6440 vs 0.7681
calibration.csv                  1.1940  DIFFERS at ('A', 'text_bilstm', np.int64(1)) / temperature: 1.4650 vs 2.6590
robustness.csv                   0.0194  ok
affected_only_C.csv              0.0158  ok
sensitivity.csv                          missing in reproduction
shortcut_mora.csv                0.1491  DIFFERS at ('fusion_cnn', np.int64(1)) / flip_rate_token: 0.2803 vs 0.1312

13 tables compared, tolerance 0.02: some values differ
```

Seven of the 13 tables differ by more than 0.02, and `sensitivity.csv` is listed as missing
(that table is not rebuilt in `train` mode). So this check does not reproduce the README's
claim that the results are the same. Test macro-F1 (mean of seeds 0 to 2) is close to the
committed values, with differences of at most 0.009, and the ranking of the models is the
same:

| Model | Part | Committed | Here |
|---|---|---|---|
| Text, TextCNN | A | 0.8039 | 0.7948 |
| Text, BiLSTM | A | 0.7969 | 0.7876 |
| Image | A | 0.7872 | 0.7922 |
| Fusion, TextCNN | A | 0.8656 | 0.8637 |
| Fusion, BiLSTM | A | 0.8602 | 0.8591 |
| Text, TextCNN | B | 0.5552 | 0.5471 |
| Image | B | 0.5983 | 0.5952 |
| Fusion, cross-entropy | B | 0.6821 | 0.6776 |
| Fusion, class-weighted | B | 0.7342 | 0.7266 |

The larger differences are in quantities that depend on a few examples or on a fit. For
example `affected_individuals` has only nine test tweets, so one seed going from 4 correct to
0 moves the table a lot. The calibration temperature and the `mora` flip rate also changed a
lot.

## What failed or was confusing

* The comparison fails with the 0.02 tolerance. The README says the tolerance is looser for
  `train` and `full` because "GPU kernels can differ between machines". I think the
  differences come from running on a CPU with newer PyTorch and Python, but I did not test
  this, so I cannot say that is the cause. I did not check whether a second CPU run gives
  the same numbers as the first.
* The README says `full` mode reproduced the tables "exactly" on the original laptop. That
  does not hold for a CPU, and it may be worth saying so.
* `sensitivity.csv` shows "missing in reproduction" in `train` mode without explanation, in
  the same way as `shortcut_mora.csv` does in `quick` mode.
* The log has 193 scikit-learn FutureWarning lines about the default of `average`, which hide
  the progress lines.
* I ran `train` mode only once, so I cannot say how much of this is run-to-run variation.
