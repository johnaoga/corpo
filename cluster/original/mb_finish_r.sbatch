#!/bin/bash
# Finish RERUNS.md R1/R3/R4: aggregate, merge truth shards, shifted calibration, report, matched analysis.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
export PYTHONPATH="$CODE:$PYTHONPATH"
CFG=configs/v3full
RCFGS="$CFG/R1_bias_kuairec.yaml $CFG/R1_sanity_kuairec.yaml $CFG/R1_bias_ml1m.yaml $CFG/S_seeds_E_semantics_ml1m.yaml $CFG/R4_coat_ease_lambda.yaml"
for c in $RCFGS; do
  echo "== $c"; python -c "import sys; sys.path.insert(0,'$CODE'); from op_rec_cp.run import main; main()" --config $c --aggregate < /dev/null 2>&1 | grep -v " INFO " | tail -2
done
for c in $RCFGS $CFG/S_seeds_B_domain_ml1m.yaml $CFG/S_seeds_D_plaus_ml1m.yaml; do
  python $CODE/scripts/truth_eval.py --config $c --merge < /dev/null 2>&1 | grep -v " INFO " | tail -2
done
python $CODE/scripts/domain_calibration.py --datasets kuairec ml-1m --max-users 10000 --shift -1 0 1 \
       --out results/R1_calibration < /dev/null 2>&1 | tail -3
python $CODE/scripts/domain_calibration.py --datasets kuairec ml-1m --max-users 10000 --noise 1 \
       --out results/R1_calibration_noise < /dev/null 2>&1 | tail -3
python $CODE/scripts/report_v3.py --results results --out results/report < /dev/null 2>&1 | tail -5
cd ../analysis_root && python ../analyze_v3.py --root . --out matched_v3_final --col-best v_star --col-chosen v_slate 2>&1 | tail -15
echo DONE
