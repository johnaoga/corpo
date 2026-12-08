#!/bin/bash
# After the waves: merge shards, aggregate every study, merge truth / MiniZinc outputs, run the steps without slates
# (dataset statistics, anchor calibration, model size), rebuild report/data from results/ and regenerate the tables
# and figures (report/out_rerun/). Submitted by driver.sbatch; can be resubmitted alone.
#SBATCH -J oprec_finish
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x_%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source cluster/env.sh
SELECT=${SELECT:---all}
cfgs() { eval python experiments/paper_runs.py configs "$SELECT" --truth "$1"; }
for c in $(cfgs run); do echo "== $c"; oprec aggregate --config $c < /dev/null 2>&1 | grep -v " INFO " | tail -1; done
for c in $(cfgs full) $(cfgs pess); do oprec truth-eval --config $c --merge < /dev/null 2>&1 | tail -1; done
for c in $(cfgs mzn); do oprec mzn-compare --config $c --merge < /dev/null 2>&1 | tail -1; done
if [ "$SELECT" = "--all" ]; then
  oprec dataset-stats --out results/dataset_stats.csv
  oprec calibration --datasets yahoo-r3 coat kuairec ml-1m amazon-vg --max-users 10000 --out results/B_calibration
  oprec model-size --config experiments/configs/P_pairwise_ml1m.yaml --condition-index 0 8 16 --out results/model_size_ml1m.csv
fi
report/rebuild_data.sh results report/data_rerun
# the paper tables need every study: only after a full run (partial runs: see report/data_rerun/matched/REPORT_matched.md)
[ "$SELECT" = "--all" ] && \
  python report/make_tables.py --data report/data_rerun --out report/out_rerun/tables && \
  python report/make_figures.py --data report/data_rerun --out report/out_rerun/figures && \
  python report/check_paper_numbers.py --data report/data_rerun
echo DONE
