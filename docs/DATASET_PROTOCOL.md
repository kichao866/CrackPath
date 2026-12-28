# Data and split protocol

[Image manifest](../research/data/index/manifest.json) · [Counts](../research/data/index/counts.json) · [Exclusions](../research/data/index/exclusions.json) · [Pinned sources](../research/code/sources.json)

Each record identifies its image, original partition, evaluation split and scene group. The manifest also stores relative paths, spatial dimensions and image and binary-label digests. Use `id` for the image and `group` for scene-level resampling. Keep all observations from the same scene together.

| Source | Training | Validation | Primary test | Role |
| --- | ---: | ---: | ---: | --- |
| [DeepCrack](https://github.com/yhlleo/DeepCrack) | 279 | 0 | 237 | Source |
| [CRACK500](https://github.com/fyangneil/pavement-crack-detection) | 1,629 | 329 | 1,124 | Source |
| [S2DS](https://github.com/ben-z-original/s2ds) | 523 | 79 | 93 | Source |
| [SZCrack](https://github.com/symeng4442/SZCrack) | 0 | 0 | 1,407 | External |
| [SegCODEBRIM](https://zenodo.org/records/10071534) | 0 | 0 | 441 | External |
| [UAV-CrackX](https://github.com/SHAN-JH/UAV-CrackX-Datasets) | 0 | 0 | 1,200 | External |

[CFD](https://github.com/cuilimeng/CrackForest-dataset) supplies 118 development images. [PaveCrack1300](https://doi.org/10.17632/8b27pdcxv7.1) supplies 1,299 additional external images. They are separate from the 4,502 primary test images. UAV-CrackX uses the labeled entries of the provider's train partition exclusively for external evaluation. The 300 unlabelled entries are recorded separately.

## Preparing images

Use the source links and revisions in [sources.json](../research/code/sources.json). The [bootstrap program](../research/code/bootstrap.py) retrieves the inputs under each provider's terms. [prepare.py](../research/code/prepare.py) converts labels, applies exclusions and records the original assignments. [group_union.py](../research/code/group_union.py) applies the recorded group decisions.

The study maps each input to a 512 × 512 grid and uses area reduction along each axis. The default factor is four. The three `generated_*.csv.gz` files in [data/index](../research/data/index/) identify the factor, degradation mode, output dimensions and digests for the generated views. [common.py](../research/code/common.py) contains the deterministic transform for plain, blur, noise, JPEG, low light, motion blur and compound conditions. Photographs and full annotation masks remain with their providers.

