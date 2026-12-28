#!/usr/bin/env bash
set -euo pipefail
export CP_PROTOCOL=2
for s in 3407 42 2026;do
    until test -s "runs/extension/$s/inputs/done.json" && test -s "runs/crackpath2/$s/full/done.json";do sleep 15;done
    if test -s "runs/extension/$s/net/calibration.json";then continue;fi
    g="${1:-1}"
    until [ "$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 6000 ];do sleep 20;done
    echo "update graph $s"
    CUDA_VISIBLE_DEVICES="$g" python -u code/link_graph.py fit "$s" >logs/link_fit_"$s".log 2>&1
    echo "updated $s"
done
python -u code/link_graph.py freeze
