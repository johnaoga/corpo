#!/bin/bash
# One array element = one bin of packed pieces from cluster/plan.py. TASKFILE lines: bin|kind|config|idx|shard|extra.
# Submitted by the commands that plan.py writes (<out>.sh); results go to results/ under the submit directory.
#SBATCH --partition=batch
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
NW=$(nproc)
grep "^${SLURM_ARRAY_TASK_ID}|" "$TASKFILE" | while IFS='|' read -r bin kind cfg idx shard extra; do
  echo "=== $(date +%T) $kind $cfg #$idx shard=$shard $extra"
  sh=""; [ "$shard" != "-" ] && sh="--shard $shard"
  case $kind in
    run)   oprec run --config "$cfg" --condition-index "$idx" --n-workers "$NW" $sh $extra < /dev/null 2>&1 | grep -v " INFO " ;;
    truth) oprec truth-eval --config "$cfg" --condition-index "$idx" --workers "$NW" $sh $extra < /dev/null 2>&1 | grep -v " INFO " ;;
    mzn)   oprec mzn-compare --config "$cfg" --condition-index "$idx" --workers "$NW" --shard "${shard/-/0/1}" $extra < /dev/null 2>&1 | grep -v " INFO " ;;
  esac
done
echo "=== $(date +%T) bin ${SLURM_ARRAY_TASK_ID} done"
