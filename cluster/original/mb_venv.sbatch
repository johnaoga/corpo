#!/bin/bash
#SBATCH -J mb_venv
#SBATCH -p keira,cp3
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o <scratch>/op-rec-cp/oprec-v3/logs/mb_venv_%j.out
source /etc/profile >/dev/null 2>&1
set -uo pipefail
cd <scratch>/op-rec-cp/oprec-harness
module load Python/3.12.3-GCCcore-13.3.0 || exit 1
rm -rf .venv; python -m venv .venv && source .venv/bin/activate || exit 1
pip install -q --upgrade pip && pip install -q -r ../oprec-v3/requirements.txt || exit 1
python -c "import ortools, numpy, pandas, scipy, sklearn; print('ok', ortools.__version__, numpy.__version__)"
echo "nproc=$(nproc) host=$(hostname)"
cd ../oprec-v3 && source env.sh
python -m pytest -q tests/unit 2>&1 | tail -3
echo "=== smoke run"
python -m op_rec_cp.run --config configs/smoke/smoke_v3.yaml --prepare < /dev/null 2>&1 | grep -v " INFO " | tail -3
for i in 0 1 2 6 11 12 20; do python -m op_rec_cp.run --config configs/smoke/smoke_v3.yaml --condition-index $i --n-workers $(nproc) --force < /dev/null 2>&1 | grep -v " INFO " | tail -2; done
echo "=== truth"
python scripts/truth_eval.py --config configs/smoke/smoke_v3.yaml --condition-index 1 6 11 12 --workers $(nproc) --pessimistic --domains --elicit < /dev/null 2>&1 | grep -v " INFO " | tail -15
python scripts/truth_eval.py --config configs/smoke/smoke_v3.yaml --merge < /dev/null 2>&1 | tail -10
echo "=== mzn"
python scripts/mzn_compare.py --config configs/smoke/smoke_v3.yaml --condition-index 0 1 --users 12 --time-limit 10 --workers $(nproc) < /dev/null 2>&1 | grep -v " INFO " | tail -15
python scripts/mzn_compare.py --config configs/smoke/smoke_v3.yaml --merge < /dev/null 2>&1 | tail -10
echo "=== pilot_f goodreads caps"
python -m op_rec_cp.run --config configs/pilot/pilot_f.yaml --n-workers $(nproc) < /dev/null 2>&1 | grep -v " INFO " | tail -3
python -m op_rec_cp.run --config configs/pilot/pilot_f.yaml --aggregate < /dev/null 2>&1 | tail -2
awk -F, 'NR==1{for(i=1;i<=NF;i++)h[$i]=i;next}{printf "%-62s inf=%-5.1f ndcg=%-6.3f %s\n",$h["condition_id"],$h["pct_infeasible"],$h["ndcg_at_n"],substr($h["repairs"],1,90)}' results_pilot/pilot_f/summary.csv
grep -o '"cat_upper_frac": [0-9.]*' results_pilot/pilot_f/*/metrics.json
echo DONE
