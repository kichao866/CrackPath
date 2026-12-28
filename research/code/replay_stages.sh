#!/usr/bin/env bash
# Final development stage. No test inference until release.py seals the configuration.
set -euo pipefail
export CP_PROTOCOL=2
until test -f runs/crackpath2/search.json;do sleep 20;done
for s in 3407 42 2026;do
    if test -s "runs/crackpath2/$s/full/replay/done.json";then continue;fi
    g="${1:-1}"
    until [ "$(nvidia-smi --id="$g" --query-gpu=memory.free --format=csv,noheader,nounits)" -gt 5500 ];do sleep 15;done
    CUDA_VISIBLE_DEVICES="$g" python -u code/decision_replay.py "$s" >"logs/replay_$s.log" 2>&1
    echo "ready $s"
done
python -u code/decision_replay.py select
until test -f runs/crackpath/search.json;do sleep 20;done
CP_PROTOCOL=1 python -u code/gate_selection.py
echo complete
