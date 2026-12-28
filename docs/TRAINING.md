# Training and evaluation

The [original study code](../research/code/) stores all working files relative to `research/`. The [recorded environment](../configs/training-environment.json) used Linux, Python 3.12, CUDA 12.8, PyTorch 2.8.0 and two RTX 3090 cards. The serial launcher takes one visible GPU index. Use an independent checkout for retraining so that new results stay separate from the released records.

## Prepare the study

Use Linux with Bash, a C++17 compiler, pkg-config and OpenCV development libraries. Activate the environment in each new shell.

```bash
cd research
python3.12 -m venv env
source code/activate.sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r code/requirements.txt
python code/reproduce.py inputs train pairs development ablation freeze test --plan
```

The plan prints the underlying commands. Running the inputs stage downloads datasets and upstream weights, compiles the native path kernels, prepares masks and caches restoration outputs. See the [data protocol](DATASET_PROTOCOL.md) before starting.

## Main experiment

```bash
python code/reproduce.py inputs --gpu 0
python code/reproduce.py train pairs --gpu 0
python code/reproduce.py development ablation freeze --gpu 0
python code/reproduce.py test --gpu 0
```

The two queue files specify segmentation runs and baselines. For a focused run after input preparation, the core commands for seed 42 are

```bash
python code/train.py segformer 42 --epochs 16
python code/stage_pairs.py 42
python code/examples.py 42
python code/learn.py 42 --variants full
```

Use a separate run directory for each workflow. The full workflow includes validation, CFD calibration, matched-parameter controls and test-set evaluation. The frozen study uses seeds 42, 3407 and 2026.

| Stage | Implementation | Output |
| --- | --- | --- |
| Segmentation | [train.py](../research/code/train.py), [networks.py](../research/code/networks.py) | Validation-selected checkpoint and threshold |
| Image pairs | [stage_pairs.py](../research/code/stage_pairs.py), [paired.py](../research/code/paired.py) | Paired maps, hidden-feature summaries and timing |
| Targets | [examples.py](../research/code/examples.py), [paths.cpp](../research/code/paths.cpp) | Actual changes in path state and joint utility |
| Learning | [learn.py](../research/code/learn.py), [crackpath.py](../research/code/crackpath.py) | Graph, budget and joint checkpoints |
| Selection | [policy.py](../research/code/policy.py), [calibrate.py](../research/code/calibrate.py) | Ranking and local subset search |
| Evaluation | [schedule.py](../research/code/schedule.py), [metrics.py](../research/code/metrics.py) | Image and path records |
| Review | [inspection.py](../research/code/inspection.py), [review_mask.py](../crackpath/review_mask.py) | Minimum and edit-inclusive covers |

## Training settings

All stages use AdamW with four images per mini-batch and four accumulated mini-batches per update. Segmentation uses 16 epochs, weight decay 0.01 and initial rates of 0.00006 for the encoder and 0.0006 for the decoder. Graph and budget stages use 18 and 12 epochs at 0.0006. Joint optimization uses six epochs at 0.00015. See the [seed-specific settings and epoch records](../configs/training/) for the exact runs.

The additional protocols are enumerated by `python code/reproduce.py all --plan`. Separate acquisition studies require the corresponding source images and upstream assets. The optional CSBSR comparison uses the [original project](https://github.com/Yuki-11/CSBSR/tree/81fe3e036d7baeefb030341afcfb24bab81272ce) and the files in [csbsr_plan.json](../research/code/csbsr_plan.json).

