# Independent check: committed checkpoints

Run on the same laptop as the quick reproduction check (HP Victus 15-fb2xxx, AMD Ryzen 7
8845HS, 15.3 GB RAM, Windows 11, Git Bash). Python 3.13.2, PyTorch 2.16.0 CPU build. The
README was tested with Python 3.10 and CUDA PyTorch 2.11.

## Commands

```
python scripts/evaluate_checkpoint.py results/checkpoints/task_A_fusion_cnn.pt
python scripts/evaluate_checkpoint.py results/checkpoints/task_B_fusion_cnn_weighted.pt
```

Each took about 8 seconds on the CPU.

## Result

Both checkpoints reproduce the numbers in the README table, and the run log
(`results/tables/experiments.csv`, runs R015 and R031).

| Task | Run | Test macro-F1 here | Test macro-F1 in README | Test accuracy here | Test accuracy in run log |
|---|---|---|---|---|---|
| A | R015 (seed 1) | 0.8653 | 0.865 | 0.8807 | 0.8807 |
| B | R031 (seed 1) | 0.7289 | 0.729 | 0.8314 | 0.8314 |

Output lines:

```
task A, fusion_cnn, seed 1, test: macro-F1 0.8653, accuracy 0.8807
task B, fusion_cnn, seed 1, test: macro-F1 0.7289, accuracy 0.8314
```

The per-class output for task B also agrees with the weighted-loss story in the README:
`affected_individuals` has 4 correct out of 9 (recall 0.444, precision 0.308), and
`rescue_volunteering_or_donation_effort` has 107 correct out of 126.

## What failed or was confusing

Nothing failed. Both runs print the same scikit-learn FutureWarning (the default of
`average` will change in version 1.12). It does not change the numbers. I only checked the
two committed checkpoints, not the other runs.
