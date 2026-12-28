#!/usr/bin/env bash
set -euo pipefail
export CP_PROTOCOL=1
for s in 3407 42 2026;do
 until test -f "runs/crackpath/$s/full/done.json";do sleep 15;done
 echo "Checking $s"
 python -u code/diagnostics.py "$s" >"logs/diagnostics_$s.log" 2>&1
 python -u code/eval_graph.py "$s" --mode dev --cached --workers 8 >"logs/dev_$s.log" 2>&1
 python -u code/calibrate.py "$s" >"logs/calibrate_$s.log" 2>&1
 echo "Validated $s"
done
python -u code/calibrate.py freeze
