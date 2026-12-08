source ./env.sh >/dev/null 2>&1
CODE=$PWD/slurm/frozen/mb3; export PYTHONPATH=$CODE:$PYTHONPATH
for C in configs/v3full/R2_unconsumed_kuairec.yaml configs/v3full/C_truth_coat_ease100.yaml; do
  python -c "import sys; sys.path.insert(0, \"$CODE\"); from op_rec_cp.run import main; main()" --config $C --aggregate < /dev/null 2>&1 | grep -v " INFO " | tail -1
  python $CODE/scripts/truth_eval.py --config $C --merge < /dev/null 2>&1 | grep -v " INFO " | tail -1
done
python $CODE/scripts/report_v3.py --results results --out results/report < /dev/null 2>&1 | tail -1
for s in R2_unconsumed_kuairec C_truth_coat_ease100; do echo "$s $(($(wc -l < results/$s/summary.csv)-1)) runs $(($(wc -l < results/$s/truth_summary.csv)-1)) truth"; done
cd ../analysis_root && python ../analyze_v3.py --root . --out matched_v3_final --col-best v_star --col-chosen v_slate 2>&1 | grep -v "^\[warn\] regret: no reference for (.ml-1m., .*, 42)" | tail -12
