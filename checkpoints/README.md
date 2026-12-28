# Released models

The clone contains the files required for fourfold prediction. [manifest.json](manifest.json) lists each file, byte count and digest.

| Seed | Segmentation weights | Selected epoch | Cutoff on 0–255 | Graph and ranking weights |
| ---: | --- | ---: | ---: | --- |
| 42 | [best.pt](segformer/42/best.pt) | 16 | 136 | [joint.pt](crackpath2/42/full/joint.pt) |
| 3407 | [best.pt](segformer/3407/best.pt) | 15 | 160 | [joint.pt](crackpath2/3407/full/joint.pt) |
| 2026 | [best.pt](segformer/2026/best.pt) | 16 | 160 | [joint.pt](crackpath2/2026/full/joint.pt) |

The shared restorer is [Real-ESRGAN general x4v3](realesr-general-x4v3.pth). The [MiT-B0 configuration](mit-b0/config.json) defines the encoder. The segmentation weights already include the fine-tuned encoder.

Each `crackpath2/SEED/full/` directory contains the separate graph, budget and direct-regression models alongside the joint model. `matched` uses self-messages with matched parameter count, `no_state` removes state features, `no_I` drops interaction supervision, `no_graph` uses independent prediction, and `plain` also removes state features. Learned fusion weights are in [fusion](fusion/).

Use the [model card](../docs/MODEL_CARD.md) for the input and output conventions. The [NVIDIA license](../docs/licenses/NVIDIA-SegFormer.txt) and [Real-ESRGAN license](../docs/licenses/Real-ESRGAN.txt) accompany their respective components.

