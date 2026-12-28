# CrackPath | Numerical research data

**Paper**  
How local edits change crack connectivity in low-resolution inspection images

**Author**  
Qi Zhao, Guidaojiaotong Polytechnic Institute

## What is included

The main experiment uses a fourfold reduction along each axis, bicubic interpolation for the initial map, Real-ESRGAN for the restored image, SegFormer-B0 for both segmentations and a 512 × 512 evaluation grid. All images in the main comparison are eligible for restoration. The three random seeds are 42, 3407 and 2026.

There are 4,502 images from 1,536 scene groups in each run. DeepCrack contributes 237 images, CRACK500 1,124, S2DS 93, SZCrack 1,407, SegCODEBRIM 441 and UAV-CrackX 1,200. Predictions are repeated across seeds. The scene group identifies related views. CFD served as a development dataset. PaveCrack1300 and the complete-frame experiments are reported separately in the figure data.

The archive contains derived measurements and the verification program. Original photographs, training images, annotation masks and trained networks are outside its scope. The paper identifies the providers of the source images and annotations in Sections 4.1 and 5.8. Their terms govern access to the original datasets.

## Reproduce the main counts

Extract the archive and run the following command from the extracted directory with Python 3.9 or newer.

    python verify.py

Only the Python standard library is required. The program checks image identities and sampling counts, recalculates connection transitions from the point-pair records, reconciles all 16 configurations, and reconstructs the mixed-outcome counts, pixel reversals, review area and ranking results. It reads the supplied records and does not train or call any model. The scene bootstrap intervals and the paired test results are stored in the figure folders.

## Files and keys

Tables are UTF-8 comma-separated text with a header row. Files ending in .csv.gz are gzip-compressed CSVs. Empty rates indicate an unavailable denominator. Keep identifiers as strings.

- crackpath_predictions.csv contains one record per seed and image, for a total of 13,506 records. Join on seed and id. The dataset name is ds, and group identifies the scene used for clustered analysis.
- method_comparison.csv.gz contains 216,096 records. Join on seed, id and method. The 16 configurations use the same six test sets. Other backbones, restorers and transfer experiments appear in the numerical figure data.
- paths_42.csv.gz, paths_3407.csv.gz and paths_2026.csv.gz contain 103,499 point-pair records per run. A record is identified by the seed in its filename, the image id and the within-image route index. Rows describe the transition from the initial map to the selected CrackPath map.
- figures/Fig01 through figures/Fig12 contain CSV and JSON extracts corresponding to the numbered figures. Files within these folders may include different cohorts. Use the indicated dataset, method, condition, budget, level, cohort or seed when selecting rows. Counts for the six primary test sets exclude separate transfer cohorts.

## Connection states

A positive path follows one reference trace. A negative pair has anchors on different reference components. The positive-path evaluation includes the coverage requirement in Section 3.2. A negative pair is linked if the matched anchors belong to the same predicted component.

- negative is zero for a positive path and one for a negative pair. before and after are binary connection states, where one denotes linked. The state columns in the other tables use prefix p or n followed by these two digits.
- p01 counts recovered paths. p10 counts new breaks. n01 counts new false links. n10 counts removed false links. The 00 and 11 states count pairs whose connection status did not change. positive_paths and negative_paths are the corresponding totals.
- start_flat and end_flat are zero-based row-major indices on the 512 × 512 grid. Use divmod(index, 512) to obtain row and column. reference_length is the length of the reference route for a positive path and the anchor separation for a negative pair. coverage and max_gap are path measures, interpreted for positive paths.
- A mixed prediction has at least one correction (p01 + n10 > 0) and one new error (p10 + n01 > 0). Several events can occur in a single prediction. An improved image IoU means a strictly positive difference from initial_iou.

## Review variables

The spatial experiment uses an 8 × 8 grid. Counts of marked blocks become area fractions when divided by 64. The average is over all predictions, including unchanged maps.

- min is the smallest number of blocks covering the affected connections and losses of coverage. visible adds the requirement that every edit be visible. radius counts blocks selected by the smallest uniform margin satisfying the same requirements. greedy counts blocks selected by the greedy rule.
- edited and padded count blocks touching an edit and blocks selected with a four-pixel margin, respectively. changed_pixels counts all changed pixels. removed counts foreground pixels deleted by editing.
- merged is the number of initial component pairs overlapping a common final component, summed over final components. block_pairs counts newly linked block pairs. new_pairs counts all newly linked location pairs. old_pairs restricts the latter to locations that both had a match before editing.
- lost_pairs counts newly unlinked location pairs. lost_cov counts locations that lost coverage. These scores are computed without reference annotations. Event counts from the annotations are used to evaluate the ordering.
- For the review simulation, rank separately within each dataset and seed. At a tied cutoff, divide the remaining budget evenly among the tied images. Pool event counts after applying these fractional weights. The simulation measures the share of events in the opened images.

## Configuration and metric names

- direct_lr applies the segmenter at low resolution. bicubic and real use bicubic and restored inputs, respectively. union combines both masks. learned_fusion uses a learned residual. closing and geometry are geometric controls.
- independent and pair use node scores alone and node plus pair scores, respectively. crackpath is the full method. no_state omits transition supervision. no_I omits pair interaction targets. matched passes self-messages in the parameter-matched control. no_graph omits the graph. plain omits both graph and state supervision. separate omits joint training.
- tp, fp, fn and tn count pixels. iou, dice, precision, recall, cldice, boundary_f1 and apls are dimensionless. connected and false_link are per-image rates for the corresponding eligible pairs. longest_gap and length_error use evaluation-grid pixels. utility follows Eq. (2). The analysis distinguishes mean image IoU from IoU computed from pooled counts.

## Finding the results

- Fig01 contains the worked example and the overlap results. Fig02 contains records from the edit-graph example. Fig03 provides the transitions and example interactions. Fig04 provides the review-block examples. Fig05 records cohort counts and distributions of foreground area. For each test image, the foreground share in percent is 100 times the sum of true-positive and false-negative pixels divided by 512 squared. Count each image once. The foreground.csv table reports sample size, the number of empty masks and the 10th, 25th, 50th, 75th and 90th percentiles.
- Fig06 contains accuracy, threshold comparisons and paired test results. Fig07 contains costs, error counts and event statistics. Fig08 contains restoration budgets and ablations. Fig09 contains the reference-guided selection comparisons.
- Fig10/replay.csv covers 161 mixed predictions. A positive undo_n counts at least one feasible withdrawal. A positive free_n indicates feasibility after reconsidering all candidate regions. In Fig10/outcomes.csv, select cohort equal to six to recover the 78 cases remaining after region selection. pixel equal to one denotes a feasible pixel solution. pixel_changes is the minimum number of reversals for a feasible solution.
- Fig11 contains block coverage, adaptive margins and simulated review order. In triage_all_boot.csv, Main denotes the six primary test sets. Select frac equal to 0.1 and contrast equal to share for the top-tenth comparisons. Points and intervals in this file are percentages.
- Fig12 contains the acquisition and complete-frame comparisons, including the DamCrack example.

Agreement counts conditional on reference annotations describe the result of examining alternative edits with the reference available. The unannotated review rule uses changes between predicted maps. Their different inputs determine how to interpret the reported numbers.
