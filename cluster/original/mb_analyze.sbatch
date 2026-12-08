#!/bin/bash
# analyze_v3.py on the current manneback results (RERUNS.md step 0).  Submit from oprec-v3/.
#SBATCH -J mb_analyze
#SBATCH -p keira,cp3
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
cd ../analysis_root
python ../analyze_v3.py --root . --inspect 2>&1 | head -30
python ../analyze_v3.py --root . --out matched_v3 --col-best v_star --col-chosen v_slate 2>&1 | tail -20
