#!/usr/bin/env bash
# Complete source-only direct calibration and verify the newly built graph labels.
set -euo pipefail
export CP_PROTOCOL=2
gpu="${1:-1}"
until test -s runs/segformer/42/done.json && test -s runs/segformer/3407/done.json && test -s runs/segformer/2026/done.json;do sleep 15;done
until [ "$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 6200 ];do sleep 15;done
CUDA_VISIBLE_DEVICES="$gpu" python -u code/direct_calibration.py
for s in 42 3407 2026;do
 until test -s runs/graph_data/"$s"/dev.npz;do sleep 12;done
done
python -u code/check_supervision.py
python -u code/figure_evidence.py
echo Verified
