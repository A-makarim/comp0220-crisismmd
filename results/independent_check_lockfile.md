# Independent check: pinned versions in `requirements-lock.txt`

Run on the same laptop as the quick reproduction check (HP Victus 15-fb2xxx, AMD Ryzen 7
8845HS, 15.3 GB RAM, Windows 11, Git Bash).

## What I did

The lock file says it was made with Python 3.10.11 and the CUDA build of PyTorch. Only
Python 3.13.2 is installed on this laptop, so I could not test Python 3.10. I made a new
virtual environment on Python 3.13.2 and installed the pinned versions with the CPU build of
PyTorch:

```
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-lock.txt
pip install -e .
```

Then I ran `bash scripts/reproduce.sh quick` (with `OUT=results_repro_lock`).

## Result

* Every pinned version installed without errors on Python 3.13.2. Installed versions match
  the lock file: torch 2.11.0 (CPU), torchvision 0.26.0 (CPU), numpy 2.2.6, pandas 2.3.3,
  scikit-learn 1.7.2, scipy 1.15.3, matplotlib 3.10.7, Pillow 12.3.0, codecarbon 3.3.3,
  pytest 8.4.2.
* Setup took about 3 min 50 s. The quick run took 98 s and exited with code 0.
* The comparison ended with:

```
13 tables compared, tolerance 0.0005: all within tolerance
```

All 13 tables had a largest difference of 0.0000, the same as in the run with the newest
versions of the packages (torch 2.16.0, scikit-learn latest, Python 3.13.2).

## What failed or was confusing

Nothing failed. This only shows that the pinned versions install and give the same tables on
Python 3.13.2 with a CPU build. It does not show that Python 3.10 works, which is what the
lock file header states, and I did not run `train` or `full` mode. The same
`shortcut_mora.csv` "missing in reproduction" line appears as in the other check.
