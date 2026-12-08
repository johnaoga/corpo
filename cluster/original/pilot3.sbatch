#!/bin/bash
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -J oprec-pilot3
#SBATCH -o logs/pilot3_%j.out
cd "$SLURM_SUBMIT_DIR"; source env.sh
A="--config configs/full_ablation_ml1m.yaml --max-users 300 --set out_dir=results_pilot"
python -m op_rec_cp.run $A --prepare && python -m op_rec_cp.run $A && python -m op_rec_cp.run $A --aggregate
