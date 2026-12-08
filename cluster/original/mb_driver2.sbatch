#!/bin/bash
# Manneback, second half of mb_driver: plan + submit the truth and MiniZinc waves after the run arrays
# (RUNIDS=":id1:id2...", exported at submission), then the finish job.  Submit from oprec-v3/.
#SBATCH -J mb_driver2
#SBATCH -p keira,cp3
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:30:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
W=mb1
CFG=configs/v3full
PART=keira,cp3
export CODE=$PWD/slurm/frozen/$W
DEP="--dependency=afterany$RUNIDS"
TCFGS=$(ls $CFG/{A_contrast_ml1m,B_*,C_*,D_*,E_*}.yaml | grep -v goodreads)
python slurm/plan.py --configs $TCFGS --kind truth --extra "--pessimistic --domains --elicit" --cost-mult 3 \
       --target-min 60 --out slurm/waves/${W}t --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --sbatch-extra="$DEP"
python slurm/plan.py --configs $CFG/P_mzn_ml1m.yaml --kind mzn --target-min 60 --out slurm/waves/${W}m \
       --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --sbatch-extra="$DEP"
IDS2=""
while read -r cmd; do IDS2="$IDS2:$(eval "$cmd")"; done < <(grep -h '^sbatch' slurm/waves/${W}t.sh slurm/waves/${W}m.sh)
echo "truth/mzn arrays: $IDS2"
FIN=$(sbatch --parsable -J mb_finish -p $PART -c 4 --mem=32G -t 02:00:00 --dependency=afterany$RUNIDS$IDS2 \
      -o logs/%x_%j.out --export=ALL,CODE=$CODE slurm/mb_finish.sbatch)
echo "finish job: $FIN"
