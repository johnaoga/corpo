#!/bin/bash
# R2 rows 28-33 (point imputation and opt1 at delta 0.5): plan run + truth, keep only the new condition indices
# (1-based, >= 28), submit, then a finish job that aggregates, merges truth and reruns analyze_v3.
# Run inside an allocation (python), from oprec-v3/.
set -euo pipefail
source env.sh
export CODE=$PWD/slurm/frozen/mb3
C=configs/v3full/R2_unconsumed_kuairec.yaml
PART=keira,cp3
PLAN="--target-min 60 --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --pilot results results_pilot"
keep() {
  awk -F"|" "BEGIN{OFS=\"|\"} { if (\$4 >= 28) { if (!(\$1 in m)) m[\$1] = n++; \$1 = m[\$1]; print } }" "$1" > "$1.tmp"
  mv "$1.tmp" "$1"; awk -F"|" "{print \$1}" "$1" | sort -n | tail -1; }
python slurm/plan.py --configs $C --kind run --out slurm/waves/mb3b $PLAN > /dev/null
ls slurm/waves/mb3b*.tasks
TF=$(ls slurm/waves/mb3b.*.tasks | head -1); MEM=$(basename $TF .tasks | sed "s/mb3b.//")
cut -d"|" -f3,4 $TF | sort -u | head -3
NB=$(keep $TF)
R=$(sbatch --parsable -J mb3b_$MEM -p $PART -c 8 --mem=$MEM -t 03:00:00 --array=0-$NB -o logs/%x_%A_%a.out \
    --export=ALL,TASKFILE=$TF slurm/tasks.sbatch)
python slurm/plan.py --configs $C --kind truth --extra "--pessimistic --domains --elicit" --cost-mult 3 --out slurm/waves/mb3bt $PLAN > /dev/null
TT=$(ls slurm/waves/mb3bt.*.tasks | head -1); MT=$(basename $TT .tasks | sed "s/mb3bt.//")
NT=$(keep $TT)
T=$(sbatch --parsable -J mb3bt_$MT -p $PART -c 8 --mem=$MT -t 03:00:00 --dependency=afterany:$R --array=0-$NT \
    -o logs/%x_%A_%a.out --export=ALL,TASKFILE=$TT slurm/tasks.sbatch)
FIN=$(sbatch --parsable -J mb_finish_r2b -p $PART -c 8 --mem=64G -t 02:00:00 --dependency=afterany:$R:$T \
      -o logs/%x_%j.out --export=ALL,CODE=$CODE --wrap "
source ./env.sh; export PYTHONPATH=$CODE:\$PYTHONPATH
python -c \"import sys; sys.path.insert(0,); from op_rec_cp.run import main; main()\" --config $C --aggregate < /dev/null 2>&1 | grep -v  INFO  | tail -2
python $CODE/scripts/truth_eval.py --config $C --merge < /dev/null 2>&1 | grep -v  INFO  | tail -2
python $CODE/scripts/report_v3.py --results results --out results/report < /dev/null 2>&1 | tail -3
cd ../analysis_root && python ../analyze_v3.py --root . --out matched_v3_final --col-best v_star --col-chosen v_slate 2>&1 | tail -15
echo DONE")
echo "run $R ($((NB+1)) tasks: $(wc -l < $TF) pieces)  truth $T ($((NT+1)) tasks)  finish $FIN"
cat $TF
