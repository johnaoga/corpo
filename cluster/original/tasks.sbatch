#!/bin/bash
# One array element = one bin of packed pieces from slurm/plan.py (TASKFILE lines: bin|kind|config|idx|shard|extra).
# CODE = frozen snapshot of op_rec_cp/ + scripts/ for this wave (slurm/frozen/<wave>), so later edits of the
# working tree never change what a running wave imports. Results are written relative to the repo root.
#SBATCH --partition=batch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
CODE=${CODE:-$PWD}
NW=$(nproc)
PY="import sys; sys.path.insert(0, '$CODE'); sys.argv[0] = 'op_rec_cp.run'; from op_rec_cp.run import main; main()"
grep "^${SLURM_ARRAY_TASK_ID}|" "$TASKFILE" | while IFS='|' read -r bin kind cfg idx shard extra; do
  echo "=== $(date +%T) $kind $cfg #$idx shard=$shard $extra"
  sh=""; [ "$shard" != "-" ] && sh="--shard $shard"
  case $kind in
    run)   python -c "$PY" --config "$cfg" --condition-index "$idx" --n-workers "$NW" $sh $extra < /dev/null 2>&1 | grep -v " INFO " ;;
    truth) PYTHONPATH="$CODE:$PYTHONPATH" python "$CODE/scripts/truth_eval.py" --config "$cfg" --condition-index "$idx" --workers "$NW" $sh $extra < /dev/null 2>&1 | grep -v " INFO " ;;
    mzn)   PYTHONPATH="$CODE:$PYTHONPATH" python "$CODE/scripts/mzn_compare.py" --config "$cfg" --condition-index "$idx" --workers "$NW" --shard "${shard/-/0/1}" $extra < /dev/null 2>&1 | grep -v " INFO " ;;
  esac
done
echo "=== $(date +%T) bin ${SLURM_ARRAY_TASK_ID} done"
