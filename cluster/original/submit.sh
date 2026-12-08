#!/bin/bash
# Usage: slurm/submit.sh CONFIG.yaml N_CONDITIONS [CPUS_PER_TASK=64] [MEM=128G] [TIME=12:00:00] [MAX_PARALLEL=16]
# Optional env AFTER=<jobid>: start only after that job succeeded.
# Submits: prepare (caches) -> job array (one task per condition) -> aggregate (summary.csv).
set -euo pipefail
CONFIG=$1; NCOND=$2; CPUS=${3:-64}; MEM=${4:-128G}; TIME=${5:-12:00:00}; PAR=${6:-16}
NAME=$(basename "$CONFIG" .yaml)
mkdir -p logs
PREP=$(sbatch --parsable -J "prep_$NAME" -c 8 --mem=64G -t 02:00:00 ${AFTER:+--dependency=afterok:$AFTER} \
       --export=ALL,CONFIG="$CONFIG",STEP_ARGS="--prepare" slurm/step.sbatch)
ARR=$(sbatch --parsable -J "$NAME" -c "$CPUS" --mem="$MEM" -t "$TIME" --array=0-$((NCOND-1))%"$PAR" \
      --dependency=afterok:$PREP --export=ALL,CONFIG="$CONFIG" slurm/condition.sbatch)
AGG=$(sbatch --parsable -J "agg_$NAME" -c 2 --mem=16G -t 00:30:00 --dependency=afterany:$ARR \
      --export=ALL,CONFIG="$CONFIG",STEP_ARGS="--aggregate" slurm/step.sbatch)
echo "prepare=$PREP array=$ARR aggregate=$AGG"
