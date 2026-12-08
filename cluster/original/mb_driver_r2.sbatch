#!/bin/bash
# Manneback, RERUNS.md R2 (KuaiRec, never-consumed items in the rating scope). Tests -> freeze (mb3) -> run ->
# truth -> finish (aggregate, truth merge, analyze_v3 after the R1/R3/R4 finish job FINR if given).
#SBATCH -J mb_driver_r2
#SBATCH -p keira,cp3
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
W=mb3
CFG=configs/v3full
PART=keira,cp3
(cd tests/unit && python -m pytest -q -x . 2>&1 | tail -3) | tee /dev/stderr | grep -q " passed" || { echo "TESTS FAILED"; exit 1; }
rm -rf slurm/frozen/$W && mkdir -p slurm/frozen/$W && cp -r op_rec_cp scripts slurm/frozen/$W/ && ln -sfn ../../../tools slurm/frozen/$W/tools
export CODE=$PWD/slurm/frozen/$W
C=$CFG/R2_unconsumed_kuairec.yaml
python -m op_rec_cp.run --config $C --prepare < /dev/null 2>&1 | grep -v " INFO " | tail -2
PLAN="--target-min 60 --partition $PART --cpus 8 --workers 8 --slow 2.0 --min-limit 30 --pilot results results_pilot"
python slurm/plan.py --configs $C --kind run --out slurm/waves/$W $PLAN
RUNIDS=""
while read -r cmd; do RUNIDS="$RUNIDS:$(eval "$cmd")"; done < <(grep '^sbatch' slurm/waves/$W.sh)
python slurm/plan.py --configs $C --kind truth --extra "--pessimistic --domains --elicit" --cost-mult 3 \
       --out slurm/waves/${W}t $PLAN --sbatch-extra="--dependency=afterany$RUNIDS"
IDS2=""
while read -r cmd; do IDS2="$IDS2:$(eval "$cmd")"; done < <(grep -h '^sbatch' slurm/waves/${W}t.sh)
echo "run: $RUNIDS truth: $IDS2 (after R1 finish: ${FINR:-none})"
FIN=$(sbatch --parsable -J mb_finish_r2 -p $PART -c 8 --mem=64G -t 02:00:00 \
      --dependency=afterany$RUNIDS$IDS2${FINR:+:$FINR} -o logs/%x_%j.out --export=ALL,CODE=$CODE --wrap "
source ./env.sh; export PYTHONPATH=$CODE:\$PYTHONPATH
python -c \"import sys; sys.path.insert(0,'$CODE'); from op_rec_cp.run import main; main()\" --config $C --aggregate < /dev/null 2>&1 | grep -v ' INFO ' | tail -2
python $CODE/scripts/truth_eval.py --config $C --merge < /dev/null 2>&1 | grep -v ' INFO ' | tail -2
python $CODE/scripts/report_v3.py --results results --out results/report < /dev/null 2>&1 | tail -3
cd ../analysis_root && python ../analyze_v3.py --root . --out matched_v3_final --col-best v_star --col-chosen v_slate 2>&1 | tail -15
echo DONE")
echo "finish job: $FIN"
