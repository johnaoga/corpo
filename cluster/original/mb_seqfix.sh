#!/bin/bash
# Rerun the sequential (expseq) exposure conditions of X4/R5 with the quota fix (frozen code mb4: cp_model posts
# UserExtras.quotas). Old results are moved to results_backup_seq_noquota/. Run from oprec-v3/ on the login node.
set -euo pipefail
export CODE=$PWD/slurm/frozen/mb4
mkdir -p logs results_backup_seq_noquota
IDS=""
for st in X4_exposure_ml1m X4_exposure_goodreads R5_exposure_noopt_ml1m R5_exposure_noopt_goodreads; do
  mkdir -p results_backup_seq_noquota/$st
  for d in results/$st/*expseq*; do [ -d "$d" ] && mv "$d" results_backup_seq_noquota/$st/; done
  case $st in *goodreads) MEM=24G;; *) MEM=16G;; esac
  for k in 2 3 6 7 10 11; do
    id=$(sbatch --parsable -J seqfix_${st}_$k -p keira,cp3 -c 2 --mem=$MEM -t 12:00:00 -o logs/%x_%j.out \
         --export=ALL,CODE=$CODE --wrap "set +u; source ./env.sh; export PYTHONPATH=$CODE:\$PYTHONPATH
python -c \"import sys; sys.path.insert(0,'$CODE'); import op_rec_cp.cp_model as m; print('code', m.__file__); from op_rec_cp.run import main; main()\" --config configs/v3full/$st.yaml --condition-index $k --force < /dev/null")
    IDS="$IDS:$id"
  done
done
FIN=$(sbatch --parsable -J seqfix_finish -p keira,cp3 -c 8 --mem=64G -t 02:00:00 --dependency=afterany$IDS \
      -o logs/%x_%j.out --export=ALL,CODE=$CODE --wrap "set +u; source ./env.sh; export PYTHONPATH=$CODE:\$PYTHONPATH
for st in X4_exposure_ml1m X4_exposure_goodreads R5_exposure_noopt_ml1m R5_exposure_noopt_goodreads; do
  python -c \"import sys; sys.path.insert(0,'$CODE'); from op_rec_cp.run import main; main()\" --config configs/v3full/\$st.yaml --aggregate < /dev/null 2>&1 | grep -v ' INFO ' | tail -2
done
python $CODE/scripts/report_v3.py --results results --out results/report < /dev/null 2>&1 | tail -3
cd ../analysis_root && python ../analyze_v3.py --root . --out matched_v3_fb4 --col-best v_star --col-chosen v_slate 2>&1 | tail -8
echo DONE")
echo "runs $IDS finish $FIN"
