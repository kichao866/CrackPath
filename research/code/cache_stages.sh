#!/usr/bin/env bash
# Called after both base queues have begun. Only completed checkpoints may be cached.
set -euo pipefail
for s in 3407 42 2026; do
  until test -f "runs/segformer/$s/done.json"; do sleep 15; done
  g=1
  if [ "$s" = 42 ];then g=0;fi
  until [ "$(nvidia-smi --id=$g --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 8000 ];do sleep 20; done
  echo "start $s"
  CUDA_VISIBLE_DEVICES=$g python -u code/stage_pairs.py "$s" >"logs/paired_$s.log" 2>&1
  python -u code/examples.py "$s" >"logs/examples_$s.log" 2>&1
  echo "ready $s"
done
