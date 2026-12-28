# Replaying mixed predictions

The main cohort contains 161 predictions that correct a connection error and introduce another. The separate PaveCrack1300 cohort has 11. Files in `data/` and `Pave/data/` contain the initial prediction, region indices, selected edits, sampled routes and counts needed to replay those decisions.

Run from the repository root with a Python 3.12 environment.

```bash
python -m pip install numpy pandas scipy opencv-python-headless python-sat==1.9.dev27
python research/analysis/check_results.py
python research/analysis/replay_settings.py research/analysis outputs/replay
```

[separation.csv](separation.csv) records region-level feasibility. [cuts.csv](cuts.csv) tests straight splits. [exact.csv](exact.csv) records the minimum pixel reversals for cases that require a finer choice. Select `cohort=six` to reproduce the 78 primary cases.

To repeat the optimization, work in a separate copy. The following commands write new derived records there.

```bash
python research/analysis/recompute.py regions --workers 2
python research/analysis/recompute.py cuts
python research/analysis/recompute.py pixels
```

The reference annotation supplies the desired connection states for this analysis. The review command in the [main package](../../crackpath/review_mask.py) uses the two predictions alone.

