#!/bin/bash
# Merge shards, aggregate every study, merge the truth / MiniZinc outputs and build REPORT_v3.md.
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
export PYTHONPATH="$CODE:$PYTHONPATH"
for c in configs/v3full/*.yaml; do
  echo "== $c"; python -c "import sys; sys.path.insert(0,'$CODE'); from op_rec_cp.run import main; main()" --config $c --aggregate < /dev/null 2>&1 | grep -v " INFO " | tail -2
done
for c in configs/v3full/{A_contrast_ml1m,B_*,C_*,D_*,E_*}.yaml; do
  case $c in *goodreads*) continue;; esac
  python $CODE/scripts/truth_eval.py --config $c --merge < /dev/null 2>&1 | grep -v " INFO " | tail -2
done
python $CODE/scripts/mzn_compare.py --config configs/v3full/P_mzn_ml1m.yaml --merge < /dev/null 2>&1 | tail -3
python $CODE/scripts/domain_calibration.py --datasets yahoo-r3 coat kuairec ml-1m amazon-vg --max-users 10000 < /dev/null 2>&1 | tail -3
python $CODE/scripts/report_v3.py --results results --out results/report < /dev/null 2>&1 | tail -5
echo DONE
