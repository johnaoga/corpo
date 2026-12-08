#!/bin/bash
# Generic single step (prepare caches / aggregate).  Submitted by slurm/submit.sh.
#SBATCH --partition=batch
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
python -m op_rec_cp.run --config "$CONFIG" $STEP_ARGS
