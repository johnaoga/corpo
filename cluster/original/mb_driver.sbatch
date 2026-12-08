#!/bin/bash
# Manneback driver: build caches, plan the v3 waves (run -> truth + mzn -> merge/report) and submit them.
# Python only runs here, inside this job.  Submit from oprec-v3/:  sbatch slurm/mb_driver.sbatch
#SBATCH -J mb_driver
#SBATCH -p keira,cp3
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 03:00:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
W=mb1
CFG=configs/v3full
PART=keira,cp3
mkdir -p slurm/waves slurm/frozen logs
# frozen code snapshot for every task of these waves
rm -rf slurm/frozen/$W && mkdir -p slurm/frozen/$W && cp -r op_rec_cp scripts slurm/frozen/$W/ && ln -sfn ../../../tools slurm/frozen/$W/tools
export CODE=$PWD/slurm/frozen/$W
RUNCFGS=$(ls $CFG/*.yaml | grep -v P_mzn)
echo "=== $(date +%T) prepare caches"
for c in $RUNCFGS $CFG/P_mzn_ml1m.yaml; do
  python -m op_rec_cp.run --config $c --prepare < /dev/null 2>&1 | grep -v " INFO " | tail -2
done
echo "=== $(date +%T) plan run wave"
python slurm/plan.py --configs $RUNCFGS --kind run --target-min 60 --out slurm/waves/$W \
       --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --ds-factor '{"goodreads-comics": 1.5, "ml-10m": 1.5}'
RUNIDS=""
while read -r cmd; do RUNIDS="$RUNIDS:$(eval "$cmd")"; done < <(grep '^sbatch' slurm/waves/$W.sh)
echo "run arrays: $RUNIDS"
DEP="--dependency=afterany$RUNIDS"
echo "=== $(date +%T) plan truth wave"
TCFGS=$(ls $CFG/{A_contrast_ml1m,B_*,C_*,D_*,E_*}.yaml | grep -v goodreads)
python slurm/plan.py --configs $TCFGS --kind truth --extra "--pessimistic --domains --elicit" --cost-mult 3 \
       --target-min 60 --out slurm/waves/${W}t --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --sbatch-extra="$DEP"
echo "=== $(date +%T) plan mzn wave"
python slurm/plan.py --configs $CFG/P_mzn_ml1m.yaml --kind mzn --target-min 60 --out slurm/waves/${W}m \
       --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --sbatch-extra="$DEP"
IDS2=""
while read -r cmd; do IDS2="$IDS2:$(eval "$cmd")"; done < <(grep -h '^sbatch' slurm/waves/${W}t.sh slurm/waves/${W}m.sh)
echo "truth/mzn arrays: $IDS2"
FIN=$(sbatch --parsable -J mb_finish -p $PART -c 4 --mem=32G -t 02:00:00 --dependency=afterany$RUNIDS$IDS2 \
      -o logs/%x_%j.out --export=ALL,CODE=$CODE slurm/mb_finish.sbatch)
echo "finish job: $FIN"
