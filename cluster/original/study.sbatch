#!/bin/bash
#SBATCH --partition=batch
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
export OMP_NUM_THREADS=1
eval "$CMD"
