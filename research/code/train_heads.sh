#!/usr/bin/env bash
set -euo pipefail
export CP_PROTOCOL=1
tag="${1:-primary}"
gpu="${2:-1}"
export CUDA_VISIBLE_DEVICES=$gpu
for seed in 3407 42 2026; do
  until test -f "runs/graph_data/$seed/dev.npz";do sleep 15;done
  until [ "$(nvidia-smi --id="$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 6200 ];do sleep 20; done
  if [[ "$tag" == primary ]];then
    variants=(full)
  elif [[ "$tag" == ablate1 ]];then
    variants=(no_state no_I matched)
  else
    variants=(no_graph plain)
  fi
  for variant in "${variants[@]}"; do
    if [[ -e "runs/crackpath/$seed/$variant/done.json" ]];then continue;fi
    echo "training $tag $seed $variant"
    python -u code/learn.py "$seed" --variants "$variant" >"logs/learn_${seed}_$variant.log" 2>&1
  done
done
