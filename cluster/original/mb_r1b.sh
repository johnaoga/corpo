#!/bin/bash
# R1 rows 8-9 (appended to the R1 configs): plan run + truth, keep only the new condition indices, submit,
# and make the R1 finish job wait for them.  Run inside an allocation (python), from oprec-v3/.
set -euo pipefail
source env.sh
export CODE=$PWD/slurm/frozen/mb2
C="configs/v3full/R1_bias_kuairec.yaml configs/v3full/R1_bias_ml1m.yaml configs/v3full/R1_sanity_kuairec.yaml"
PLAN="--target-min 60 --partition keira,cp3 --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --pilot results results_pilot"
keep() {  # $1 tasks file: keep pieces of new indices (bias >= 63, sanity >= 21), renumber bins densely
  awk -F'|' 'BEGIN{OFS="|"} { lim = ($3 ~ /sanity/) ? 21 : 63; if ($4 >= lim) { if (!($1 in m)) m[$1] = n++; $1 = m[$1]; print } }' "$1" > "$1.tmp"
  mv "$1.tmp" "$1"; awk -F'|' '{print $1}' "$1" | sort -n | tail -1; }
python slurm/plan.py --configs $C --kind run --out slurm/waves/mb2b $PLAN > /dev/null
NB=$(keep slurm/waves/mb2b.16G.tasks)
R=$(sbatch --parsable -J mb2b_16G -p keira,cp3 -c 8 --mem=16G -t 03:00:00 --array=0-$NB -o logs/%x_%A_%a.out \
    --export=ALL,TASKFILE=slurm/waves/mb2b.16G.tasks slurm/tasks.sbatch)
python slurm/plan.py --configs $C --kind truth --extra "--pessimistic --domains --elicit" --cost-mult 3 --out slurm/waves/mb2bt $PLAN > /dev/null
NT=$(keep slurm/waves/mb2bt.16G.tasks)
T=$(sbatch --parsable -J mb2bt_16G -p keira,cp3 -c 8 --mem=16G -t 03:00:00 --dependency=afterany:$R --array=0-$NT \
    -o logs/%x_%A_%a.out --export=ALL,TASKFILE=slurm/waves/mb2bt.16G.tasks slurm/tasks.sbatch)
OLD=$(scontrol show job 11499819 | grep -o "Dependency=[^ ]*" | sed 's/Dependency=//; s/_\*([a-z]*)//g; s/,afterany//g')
scontrol update job=11499819 dependency=$OLD:$R:$T
echo "run $R ($((NB+1)) tasks, $(wc -l < slurm/waves/mb2b.16G.tasks) pieces)  truth $T ($((NT+1)) tasks)"
scontrol show job 11499819 | grep -o "Dependency=[^ ]*"
