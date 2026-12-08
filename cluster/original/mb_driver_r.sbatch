#!/bin/bash
# Manneback, RERUNS.md R1 (biased anchor), R3 (seeds for robust + truth of the seed runs), R4 (Coat EASE lambda).
# Tests -> freeze code (mb2) -> caches -> run wave -> truth waves -> finish (aggregate, truth merge, shifted
# calibration, report, analyze_v3).  Submit from oprec-v3/:  sbatch slurm/mb_driver_r.sbatch
#SBATCH -J mb_driver_r
#SBATCH -p keira,cp3
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
W=mb2
CFG=configs/v3full
PART=keira,cp3
echo "=== $(date +%T) unit tests"
(cd tests/unit && python -m pytest -q -x . 2>&1 | tail -3) | tee /dev/stderr | grep -q " passed" || { echo "TESTS FAILED"; exit 1; }
rm -rf slurm/frozen/$W && mkdir -p slurm/frozen/$W && cp -r op_rec_cp scripts slurm/frozen/$W/ && ln -sfn ../../../tools slurm/frozen/$W/tools
export CODE=$PWD/slurm/frozen/$W
RCFGS="$CFG/R1_bias_kuairec.yaml $CFG/R1_sanity_kuairec.yaml $CFG/R1_bias_ml1m.yaml $CFG/S_seeds_E_semantics_ml1m.yaml $CFG/R4_coat_ease_lambda.yaml"
echo "=== $(date +%T) prepare caches"
for c in $RCFGS; do python -m op_rec_cp.run --config $c --prepare < /dev/null 2>&1 | grep -v " INFO " | tail -2; done
PLAN="--target-min 60 --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --pilot results results_pilot"
echo "=== $(date +%T) run wave"
python slurm/plan.py --configs $RCFGS --kind run --out slurm/waves/$W $PLAN
RUNIDS=""
while read -r cmd; do RUNIDS="$RUNIDS:$(eval "$cmd")"; done < <(grep '^sbatch' slurm/waves/$W.sh)
echo "run arrays: $RUNIDS"
echo "=== $(date +%T) truth wave on the existing seed runs (no dependency)"
python slurm/plan.py --configs $CFG/S_seeds_B_domain_ml1m.yaml $CFG/S_seeds_D_plaus_ml1m.yaml --kind truth \
       --extra "--pessimistic --domains --elicit" --cost-mult 3 --out slurm/waves/${W}t0 $PLAN
echo "=== $(date +%T) truth wave on the new runs"
python slurm/plan.py --configs $RCFGS --kind truth --extra "--pessimistic --domains --elicit" --cost-mult 3 \
       --out slurm/waves/${W}t $PLAN --sbatch-extra="--dependency=afterany$RUNIDS"
IDS2=""
while read -r cmd; do IDS2="$IDS2:$(eval "$cmd")"; done < <(grep -h '^sbatch' slurm/waves/${W}t0.sh slurm/waves/${W}t.sh)
echo "truth arrays: $IDS2"
FIN=$(sbatch --parsable -J mb_finish_r -p $PART -c 8 --mem=64G -t 03:00:00 --dependency=afterany$RUNIDS$IDS2 \
      -o logs/%x_%j.out --export=ALL,CODE=$CODE slurm/mb_finish_r.sbatch)
echo "finish job: $FIN"
