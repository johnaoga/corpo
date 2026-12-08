#!/bin/bash
# Seeds 7/13 reference for the matched regret analysis: plan run + truth (pessimistic only), then a finish job that
# aggregates, merges truth and reruns analyze_v3 after the R2b finish job (FIN_PREV). Run inside an allocation.
set -euo pipefail
source env.sh
export CODE=$PWD/slurm/frozen/mb3
C=configs/v3full/S_seeds_ref_ml1m.yaml
PART=keira,cp3
PLAN="--target-min 60 --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --pilot results results_pilot"
python -m op_rec_cp.run --config $C --prepare < /dev/null 2>&1 | grep -v " INFO " | tail -2 || true
python slurm/plan.py --configs $C --kind run --out slurm/waves/mb4 $PLAN
RUNIDS=""
while read -r cmd; do RUNIDS="$RUNIDS:$(eval "$cmd")"; done < <(grep "^sbatch" slurm/waves/mb4.sh)
python slurm/plan.py --configs $C --kind truth --extra=--pessimistic --cost-mult 3 \
       --out slurm/waves/mb4t $PLAN --sbatch-extra="--dependency=afterany$RUNIDS"
IDS2=""
while read -r cmd; do IDS2="$IDS2:$(eval "$cmd")"; done < <(grep -h "^sbatch" slurm/waves/mb4t.sh)
FIN=$(sbatch --parsable -J mb_finish_seedref -p $PART -c 8 --mem=64G -t 02:00:00 \
      --dependency=afterany$RUNIDS$IDS2${FIN_PREV:+:$FIN_PREV} -o logs/%x_%j.out --export=ALL,CODE=$CODE --wrap "
source ./env.sh; export PYTHONPATH=$CODE:\$PYTHONPATH
python -c \"import sys; sys.path.insert(0,); from op_rec_cp.run import main; main()\" --config $C --aggregate < /dev/null 2>&1 | grep -v  INFO  | tail -2
python $CODE/scripts/truth_eval.py --config $C --merge < /dev/null 2>&1 | grep -v  INFO  | tail -2
cd ../analysis_root && python ../analyze_v3.py --root . --out matched_v3_final --col-best v_star --col-chosen v_slate 2>&1 | tail -15
echo DONE")
echo "run: $RUNIDS truth: $IDS2 finish: $FIN"
cat slurm/waves/mb4.*.tasks
