#!/bin/bash
#SBATCH -J smoke_studies
#SBATCH -p batch
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:40:00
#SBATCH -o logs/smoke_studies_%j.out
source ./env.sh
export OMP_NUM_THREADS=1
python -m pytest -q tests/unit 2>&1 | tail -5
for op in cf mf ease; do
  python scripts/possible_topn.py --operator $op --users 4 --workers 4 --exact-users 1 --exact-items 2 --exact-time 10 --out results/_smoke/ptn 2>&1 | grep -v " INFO \|^20" | tail -20
  python scripts/robust_selection.py --operator $op --users 3 --workers 3 --out results/_smoke/rob 2>&1 | grep -iv "^20.*INFO" | tail -20
done
python scripts/debug/smoke_studies.py
