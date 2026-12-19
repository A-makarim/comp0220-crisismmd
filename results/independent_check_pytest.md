# Independent check: unit tests (`pytest`)

Run on the same laptop as the quick reproduction check (HP Victus 15-fb2xxx, AMD Ryzen 7
8845HS, 15.3 GB RAM, Windows 11, Git Bash). Python 3.13.2, PyTorch 2.16.0 CPU build, fresh
virtual environment set up with the README "Setup" steps. The README was tested with
Python 3.10.

## Command and time

`pytest` from the repository root, on `main`. It took about 12 seconds in total (pytest
itself reports 10.09 s).

## Result

All tests passed. Exit code 0. Last lines of output:

```
tests\test_train.py .........                                            [100%]

============================== warnings summary ===============================
tests/test_train.py::test_report_counts_correct_per_class
  .../sklearn/metrics/_classification.py:2148: FutureWarning: The default value of `average` will change from None to 'binary' in 1.12.
    warnings.warn(

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================= 69 passed, 1 warning in 10.09s ========================
```

## What failed or was confusing

Nothing failed. There is one warning: scikit-learn says that in version 1.12 the default
value of `average` will change, and it comes from
`test_report_counts_correct_per_class`. It does not affect the result today, but it could
break that test after a scikit-learn upgrade. I did not change anything. I only ran the
tests once, on one machine.
