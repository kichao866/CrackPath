# CrackPath

[![Python](https://img.shields.io/badge/Python-3.12-315B82)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.8.0-B84D35)](requirements.txt)
[![Models](https://img.shields.io/badge/Checkpoints-3%20seeds-176D74)](checkpoints/README.md)
[![Results](https://img.shields.io/badge/Results-4%2C502%20images-315B82)](results/README.md)

**[How local edits change crack connectivity in low-resolution inspection images](#results)**  
Qi Zhao · Guidaojiaotong Polytechnic Institute

A small addition to a crack map can close a gap and join two separate cracks in the same image.
CrackPath compares segmentations before and after restoration, scores local additions and deletions
together, and marks where the selected edits change connectivity.

<p align="center">
  <a href="assets/Fig03.png"><img src="assets/Fig03.png" width="100%" alt="Within-trace and between-trace connection changes, with three examples of interacting edits"></a>
</p>

*Each example tracks the same pair of locations as the candidate regions change. The effect of one edit can depend on which other edits are kept.*

## Start here

```bash
git clone https://github.com/kichao866/CrackPath.git
cd CrackPath
python results/verify.py
```

This command uses the Python standard library. It reads the released measurements and reproduces the main counts, review areas and method means.

| Goal | Entry point |
| --- | --- |
| Trace a result to an image, scene or path | [Numerical records and key definitions](results/README.md) |
| Run inference on an inspection image | [Pretrained models](checkpoints/README.md) |
| Review the edits between two existing masks | [Mask example](demo_data/README.md) |
| Train the segmenter, graph and restoration policy | [Training and evaluation](docs/TRAINING.md) |
| Rebuild the data splits | [Dataset protocol](docs/DATASET_PROTOCOL.md) |
| Inspect region choices and individual pixel reversals | [Case analysis](research/analysis/README.md) |
| Redraw the paper figures | [Figure sources](research/figures/README.md) |

## Installation

Use a Python 3.12 virtual environment. The default package runs on CPU. For CUDA, install a compatible PyTorch 2.8.0 and torchvision 0.23.0 pair first.

```bash
python -m venv .venv
# Linux and macOS
source .venv/bin/activate
# Windows PowerShell
# .\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

The three trained segmenters, edit graphs, ranking networks and the fourfold Real-ESRGAN restorer are included in the clone. No model download is needed for prediction.

## Predict and review

```bash
python -m crackpath predict inspection.jpg --seed 42 --quota 1 --output outputs/inspection
```

Supply a low-resolution image. Each 128 × 128 tile maps to 512 × 512 pixels. The first pass uses bicubic interpolation and SegFormer-B0. The ranking network selects tiles for restoration. A two-layer graph network then estimates the effects of individual regions and their combinations.

Use `--device cuda` for GPU inference, `--quota 0.5` to restore half the tiles, or `--style pair` to score single regions and pairs. Results include the initial and selected masks, a review mask, a color overlay and the tile decisions in JSON.

For a quick example using two supplied predictions, run

```bash
python -m crackpath review demo_data/initial.png demo_data/selected.png --output outputs/review
```

The review step uses the two masks alone. It marks every edited block and at least one endpoint block of each changed connection, together with blocks where coverage was lost.

## Results

Across six test datasets and three seeds, **161 of 13,506 predictions** corrected a connection error while introducing another. These predictions accounted for **199 of 424 new false links**. With the reference labels available, reselecting complete regions resolved 83 cases. Reversing individual pixels resolved another 56.

[![Method comparisons across the primary test sets](assets/Fig06.png)](results/figures/Fig06)

*Segmentation and connectivity at full restoration quota. Click the figure for the numerical records.*

[![Block selection, review area and review ordering](assets/Fig11.png)](results/figures/Fig11)

*The edit-inclusive review rule marked 4.20% of the grid on average. Its purpose is to direct attention to connections that changed.*

Additional plots cover [transition counts](assets/Fig07.png), [restoration budgets and ablations](assets/Fig08.png) and [reference-guided edit selection](assets/Fig09.png).

## Repository layout

```text
CrackPath/
  assets/           Paper figures
  checkpoints/      SegFormer, Real-ESRGAN, graph, ranking and ablation weights
  configs/          Training histories, search settings and evaluation protocol
  crackpath/        Importable inference and review package
  demo_data/        Paired prediction masks
  docs/             Protocols, model card and third-party notices
  research/
    code/           Training, baseline models, evaluation and native path kernels
    data/index/     Image IDs, split assignments and degradation records
    analysis/       Region and pixel replay for mixed predictions
    figures/        Plotting code for Figures 1–12
  results/          Per-image and per-path records, figure data and verification
  scripts/          Command-line workflows
```

## Citation and sources

Cite the work using [CITATION.cff](CITATION.cff). Source datasets are available from their [providers](docs/DATASET_PROTOCOL.md). The SegFormer models are for non-commercial research and evaluation under the [NVIDIA license](docs/licenses/NVIDIA-SegFormer.txt). See [third-party notices](docs/THIRD_PARTY_NOTICES.md) for the other components.

