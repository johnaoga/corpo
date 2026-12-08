#!/bin/bash
# Rebuild report/data/ from a full results folder (per-user files): the released archive (v3_results/) or your own
# rerun (results/). Then make_all.sh regenerates the tables and figures from it. ~10-20 min on 4 cores.
#
#   report/rebuild_data.sh <results root> [<output data dir, default report/data_rebuilt>]
#
# <results root> holds one folder per study (B_domain_ml1m/, E_semantics_ml1m/, ...), each with summary.csv and
# <condition_id>/{per_user.csv, truth_per_user.csv}. Optional extra inputs in the same root (written by the
# experiment steps, see experiments/studies.yaml): dataset_stats.csv, model_size_ml1m.csv, B_calibration/.
set -uo pipefail   # optional steps are skipped with a note when their studies are missing
HERE="$(cd "$(dirname "$0")" && pwd)"
[ -d "${1:-}" ] || { echo "usage: report/rebuild_data.sh <results root> [<output data dir>]  (no such directory: '${1:-}')"; exit 1; }
RES="$(cd "$1" && pwd)"
OUT="${2:-$HERE/data_rebuilt}"
mkdir -p "$OUT"/{matched,checks,solving,summaries}
echo "== summaries"
for d in "$RES"/*/; do
  s=$(basename "$d"); [ "$s" = report ] && continue
  for f in summary truth_summary mzn_summary calibration; do
    [ -f "$d/$f.csv" ] && mkdir -p "$OUT/summaries/$s" && cp "$d/$f.csv" "$OUT/summaries/$s/"
  done
done
echo "== matched-population analysis (regret, NDCG, seeds, biased anchors)"
python "$HERE/matched_analysis.py" --root "$RES" --out "$OUT/matched" --col-best v_star --col-chosen v_slate | tail -5 || true| tail -5
echo "== provider exposure and NDCG without truth (Tables 15, 16)"
python "$HERE/summarize_exposure_notruth.py" --v3 "$RES" --matched "$OUT/matched/ndcg_matched.csv" --out "$OUT/checks" \
  || echo "   skipped (needs X4_exposure_*, R5_exposure_*, A_ablation_ml10m, A_newdata and the NDCG analysis)"
echo "== infeasibility causes (Table 11)"
python "$HERE/infeasibility_causes.py" --results "$RES/A_ablation_ml1m" --out "$OUT/solving" || echo "   skipped (needs A_ablation_ml1m)"
for f in dataset_stats.csv model_size_ml1m.csv; do
  if [ -f "$RES/$f" ]; then cp "$RES/$f" "$OUT/checks/"
  else echo "   $f not in $RES: copying the released one (run the step in experiments/studies.yaml to redo it)"
       cp "$HERE/data/checks/$f" "$OUT/checks/"; fi
done
echo "== solving tables (Tables 4, 10; pairwise-rule counts)"
python "$HERE/summarize_solving.py" --v3 "$RES" --sizes "$OUT/checks/model_size_ml1m.csv" --out "$OUT/solving" \
  || echo "   skipped (needs P_pairwise_ml1m)"
echo "== R1 paired check (robust vs point at each shift)"
( cd "$HERE/checks" && python r1_robust_shift.py "$RES" > /dev/null && mv r1_robust_shift.csv "$OUT/checks/" ) || \
  echo "   skipped (needs E_semantics_* and R1_bias_* with truth_per_user.csv)"
echo "-> $OUT   next: report/make_all.sh $OUT"
