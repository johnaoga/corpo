#!/bin/bash
# R5: provider exposure without (Opt), ML-1M + Goodreads. Plan + submit run wave and a finish job that waits for
# the R2 finish (FIN2) so the final matched analysis covers everything. Run inside an allocation, from oprec-v3/.
set -euo pipefail
source env.sh
export CODE=$PWD/slurm/frozen/mb3
C="configs/v3full/R5_exposure_noopt_ml1m.yaml configs/v3full/R5_exposure_noopt_goodreads.yaml"
python -m op_rec_cp.run --config configs/v3full/R5_exposure_noopt_goodreads.yaml --prepare < /dev/null 2>&1 | grep -v " INFO " | tail -1 || true
python slurm/plan.py --configs $C --kind run --out slurm/waves/mb5 --target-min 60 --partition keira,cp3 --cpus 8 \
       --workers 8 --slow 2.0 --min-limit 30 --pilot results results_pilot --ds-factor '{"goodreads-comics": 1.5}' | grep "CPU-h\|pieces" || true
IDS=""
while read -r cmd; do IDS="$IDS:$(eval "$cmd")"; done < <(grep '^sbatch' slurm/waves/mb5.sh)
FIN=$(sbatch --parsable -J mb_finish_r5 -p keira,cp3 -c 8 --mem=64G -t 02:00:00 --dependency=afterany$IDS:${FIN2} \
      -o logs/%x_%j.out --export=ALL,CODE=$CODE --wrap "
source ./env.sh; export PYTHONPATH=$CODE:\$PYTHONPATH
for c in $C; do python -c \"import sys; sys.path.insert(0,'$CODE'); from op_rec_cp.run import main; main()\" --config \$c --aggregate < /dev/null 2>&1 | grep -v ' INFO ' | tail -2; done
python $CODE/scripts/report_v3.py --results results --out results/report < /dev/null 2>&1 | tail -3
cd ../analysis_root && python ../analyze_v3.py --root . --out matched_v3_final --col-best v_star --col-chosen v_slate 2>&1 | tail -8
echo DONE")
echo "R5 run arrays $IDS, finish $FIN"
