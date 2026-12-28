# Sources and notices

- The SegFormer configuration and fine-tuned SegFormer checkpoints derive from [NVIDIA MiT-B0](https://huggingface.co/nvidia/mit-b0). The [NVIDIA Source Code License for SegFormer](licenses/NVIDIA-SegFormer.txt) applies to these components and restricts use to non-commercial research and evaluation.
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN/tree/a4abfb2979a7bbff3f69f58f58ae324608821e27) provides SRVGGNetCompact and [the general x4v3 checkpoint](https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.5.0). The packaged class removes the BasicSR registration decorator. Copyright 2021 Xintao Wang. [BSD 3-Clause license](licenses/Real-ESRGAN.txt).
- [TorchVision](https://github.com/pytorch/vision/tree/v0.23.0) provides baseline initialization. [TorchVision license](licenses/TorchVision.txt).
- [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric), [Transformers](https://github.com/huggingface/transformers) and [segmentation_models.pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) supply model implementations.
- Comparisons use [SwinIR](https://github.com/JingyunLiang/SwinIR), [FACS-Net](https://github.com/SH-Joo/FACS), [CrackGeoFM](https://github.com/Blessing988/CrackGeoFM), [DINOv2](https://github.com/facebookresearch/dinov2), [clDice](https://github.com/jocpae/clDice) and [SCNP](https://github.com/jmlipman/SCNP-SameClassNeighborPenalization). The [source manifest](../research/code/sources.json) records revisions and download locations.
- The [dataset index](DATASET_PROTOCOL.md) lists the providers of the source photographs and annotations. Their terms apply to the original data.

These notices apply to the named components. Authorship and citation details for CrackPath are in [CITATION.cff](../CITATION.cff).

