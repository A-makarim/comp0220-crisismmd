# Independent check of `bash scripts/reproduce.sh quick`

Run on a different machine from the one the results were made on, following the
"Setup" section of the README.

## Machine

* Laptop: HP Victus 15-fb2xxx, AMD Ryzen 7 8845HS, 15.3 GB RAM, NVIDIA RTX 4060 Laptop GPU (not used: all runs used the CPU build of PyTorch)
* OS: Windows 11 Home, commands run in Git Bash
* Python 3.13.2 (the README was tested with 3.10)
* PyTorch 2.16.0 CPU build, torchvision 0.29.2 CPU build, installed from the CPU index
* Fresh virtual environment, then `pip install -r requirements.txt` and `pip install -e .`
  (the exact versions in `requirements-lock.txt` were not used)

## Time

* Setup (virtual environment and all three pip installs): about 3 min 45 s
* `bash scripts/reproduce.sh quick`: 69 s. The README says about 4 minutes on a CPU,
  so it was faster here.

## Result

The command exited with code 0 and every table matched the committed one (largest
difference 0.0000). Last lines of output:

```
=== comparison with the committed results (tolerance 0.0005)
table                        max |diff|  status
summary_A.csv                    0.0000  ok
summary_B.csv                    0.0000  ok
summary_C.csv                    0.0000  ok
per_class_B.csv                  0.0000  ok
affected_individuals_B.csv       0.0000  ok
weighting_shift_B.csv            0.0000  ok
significance.csv                 0.0000  ok
significance_C.csv               0.0000  ok
per_event.csv                    0.0000  ok
calibration.csv                  0.0000  ok
robustness.csv                   0.0000  ok
affected_only_C.csv              0.0000  ok
sensitivity.csv                  0.0000  ok
shortcut_mora.csv                        missing in reproduction

13 tables compared, tolerance 0.0005: all within tolerance
```

## What failed or was confusing

Nothing failed. A few things were unclear:

* The last table in the list, `shortcut_mora.csv`, says "missing in reproduction". The
  README explains that quick mode does not rebuild it, but the output does not say so, and
  the line looks like a problem when you first see it. It is not counted in the "13 tables".
* The log contains the words "error" and "Failed" (for example "323 misclassified test
  examples written to errors_B.csv" and a "Failed" row in the energy table). These come from
  the original run log, not from this run.
* The README says it was tested with Python 3.10. I used 3.13.2 and PyTorch 2.16, which are
  newer than the versions in `requirements-lock.txt`, and the results were still identical.
* The quick run was done only once. I did not try the `train` or `full` modes.

## Unit tests (`pytest`)

Same laptop and environment (Python 3.13.2, PyTorch 2.16.0 CPU), run from the repository
root on `main`. All tests passed in about 12 seconds (pytest reports 10.09 s):

```
======================= 69 passed, 1 warning in 10.09s ========================
```

The one warning is a scikit-learn FutureWarning from `test_report_counts_correct_per_class`:
the default value of `average` will change from None to 'binary' in version 1.12. It does not
affect the result today, but the test could break after a scikit-learn upgrade. I did not
change anything.

## Committed checkpoints

Same laptop and environment. I ran `python scripts/evaluate_checkpoint.py` on both committed
checkpoints. Each took about 8 seconds on the CPU. Both match the README table and the run
log (`results/tables/experiments.csv`):

| Task | Run | Test macro-F1 here | Test macro-F1 in README | Test accuracy here | Test accuracy in run log |
|---|---|---|---|---|---|
| A | R015 (seed 1) | 0.8653 | 0.865 | 0.8807 | 0.8807 |
| B | R031 (seed 1) | 0.7289 | 0.729 | 0.8314 | 0.8314 |

For task B, `affected_individuals` has 4 correct out of 9, and
`rescue_volunteering_or_donation_effort` has 107 correct out of 126, as in the README.
Both runs print the same scikit-learn FutureWarning. I only checked these two checkpoints.

## Pinned package versions (`requirements-lock.txt`)

Same laptop. The lock file says it was made with Python 3.10.11 and the CUDA build of
PyTorch. Only Python 3.13.2 is installed here, so I could not test Python 3.10. I made a
second virtual environment on Python 3.13.2 and installed the pinned versions with the CPU
build of PyTorch:

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pip install -e .
```

Every pinned version installed without errors and the installed versions match the file
(for example numpy 2.2.6, scikit-learn 1.7.2, scipy 1.15.3, codecarbon 3.3.3). Setup took
about 3 min 50 s. `bash scripts/reproduce.sh quick` then took 98 s, exited with code 0 and
ended with:

```
13 tables compared, tolerance 0.0005: all within tolerance
```

All 13 tables again had a largest difference of 0.0000, the same as with the newest package
versions. This does not show that Python 3.10 works. I did not run `train` or `full` mode.
