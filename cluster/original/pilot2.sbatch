#!/bin/bash
#SBATCH -p batch
#SBATCH -c 16
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -J oprec-pilot2
#SBATCH -o logs/pilot_%j.out
cd "$SLURM_SUBMIT_DIR"; source env.sh
python -c "import os; print('affinity', len(os.sched_getaffinity(0)), 'SLURM_CPUS_PER_TASK', os.environ.get('SLURM_CPUS_PER_TASK'))"
python -m op_rec_cp.run --config configs/pilot2_ml1m.yaml --prepare
python -m op_rec_cp.run --config configs/pilot2_ml1m.yaml
python -m op_rec_cp.run --config configs/pilot2_ml1m.yaml --aggregate
