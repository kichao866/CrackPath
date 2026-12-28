# CrackPath model card

**Input.** The prediction interface accepts an RGB photograph at the observed resolution. A 128 × 128 tile produces a 512 × 512 output. Larger images use overlapping tiles with a stride of 112 and tapered blending. The output mask describes a candidate crack network for visual inspection.

**Restoration.** A shared SegFormer-B0 processes bicubic and Real-ESRGAN views. The budget network sees only the initial pass. The quota is rounded to the nearest whole tile, with ties rounded up. The released [gate](../configs/gate.json) combines estimated gain, reconnection and false-link risks with cost.

**Local edits.** Positive and negative mask differences generate disjoint additions and deletions. Up to 14 regions and 42 edges enter a two-layer GINEConv model. Each node has 56 features, each edge 14, and each hidden state 128. During training, the change in utility of two regions together is compared with the sum of their individual effects. At inference, sets of at least three regions combine node and edge scores with the group prediction in a 70 to 30 ratio. The search retains four choices over three rounds.

**Review.** The two predicted masks define which nearest-component relations change. An exact vertex cover selects review blocks on an 8 × 8 grid. The edit-inclusive version also marks every changed pixel's block. A mark identifies a location to inspect on the source photograph. A crack missed by both predictions may produce no mark.

**Evaluation.** The principal comparison uses six datasets at fourfold reduction. Only reference-guided analyses use ground truth to choose corrective actions. See [results](../results/README.md) and the [dataset protocol](DATASET_PROTOCOL.md).

