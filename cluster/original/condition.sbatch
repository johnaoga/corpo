#!/bin/bash
# One ablation condition per array task.  Submitted by slurm/submit.sh.
#SBATCH --partition=batch
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
python -m op_rec_cp.run --config "$CONFIG" --condition-index "$SLURM_ARRAY_TASK_ID" \
       --n-workers "$SLURM_CPUS_PER_TASK" ${EXTRA_ARGS:-}
