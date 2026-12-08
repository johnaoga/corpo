#!/bin/bash
# C_truth Coat EASE rows with ease_lambda 100: run, truth (as C_truth: pessimistic + domains + elicit), aggregate.
set -uo pipefail
source env.sh
export CODE=$PWD/slurm/frozen/mb3
C=configs/v3full/C_truth_coat_ease100.yaml
PART=keira,cp3
PLAN="--target-min 60 --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --pilot results results_pilot"
python -m op_rec_cp.run --config $C --prepare < /dev/null 2>&1 | grep -v " INFO " | tail -2
python slurm/plan.py --configs $C --kind run --out slurm/waves/mb6 $PLAN | tail -1
RUNIDS=""
while read -r cmd; do RUNIDS="$RUNIDS:$(eval "$cmd")"; done < <(grep "^sbatch" slurm/waves/mb6.sh)
python slurm/plan.py --configs $C --kind truth --extra="--pessimistic --domains --elicit" --cost-mult 3 \
       --out slurm/waves/mb6t $PLAN --sbatch-extra="--dependency=afterany$RUNIDS" | tail -1
IDS2=""
while read -r cmd; do IDS2="$IDS2:$(eval "$cmd")"; done < <(grep -h "^sbatch" slurm/waves/mb6t.sh)
FIN=$(sbatch --parsable -J mb_finish_coat100 -p $PART -c 4 --mem=16G -t 00:30:00 \
      --dependency=afterany$RUNIDS$IDS2 -o logs/%x_%j.out --export=ALL,CODE=$CODE --wrap "
source ./env.sh; export PYTHONPATH=$CODE:\$PYTHONPATH
python -c \"import sys; sys.path.insert(0,); from op_rec_cp.run import main; main()\" --config $C --aggregate < /dev/null 2>&1 | grep -v  INFO  | tail -2
python $CODE/scripts/truth_eval.py --config $C --merge < /dev/null 2>&1 | grep -v  INFO  | tail -2
echo DONE")
echo "run: $RUNIDS truth: $IDS2 finish: $FIN"
