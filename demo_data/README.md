# Review two predicted masks

The two 512 × 512 masks are the initial and edited predictions from the review example. Each pixel is 0 or 255.

```bash
python -m pip install numpy opencv-python-headless
python -m crackpath review demo_data/initial.png demo_data/selected.png --output outputs/review
```

In `changes.png`, dark lines are retained, teal pixels are additions, and red pixels are deletions. A warm background identifies blocks for review. In `decisions.json`, blocks are numbered 0–63 from the upper left, one row at a time. The field `minimum_blocks` gives the minimum cover for changed connections and lost coverage. The field `review_blocks` additionally requires every edited block.

