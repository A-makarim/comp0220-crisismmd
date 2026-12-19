# Independent check of `bash scripts/reproduce.sh quick`

Run on a different machine from the one the results were made on, following the
"Setup" section of the README.

## Machine

* Laptop: HP Victus 15-fb2xxx, AMD Ryzen 7 8845HS, 15.3 GB RAM, no NVIDIA GPU used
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
