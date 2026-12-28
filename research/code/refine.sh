#!/usr/bin/env bash
# Development of the corrected model using paired training data, source validation and CFD only.
set -euo pipefail
export CP_PROTOCOL=2
g="${1:-0}"
export CUDA_VISIBLE_DEVICES="$g"
for s in 3407 42 2026; do
  until test -s "runs/graph_data/$s/dev.npz";do sleep 12;done
  until [ "$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 6300 ]; do sleep 15;done
  echo "$(date) training release 2, seed $s"
  if [[ ! -f "runs/crackpath2/$s/full/done.json" ]]; then
    python -u code/learn.py "$s" --variants full >> "logs/refine_${s}_full.log" 2>&1
  fi
  python -u code/diagnostics.py "$s" >"logs/diag2_$s.log" 2>&1
  python -u code/eval_graph.py "$s" --mode dev --cached --workers 8 >"logs/dev2_$s.log" 2>&1
  python -u code/calibrate.py "$s" >"logs/cal2_$s.log" 2>&1
  echo "$(date) finished release 2, seed $s"
done
python -u code/calibrate.py freeze
