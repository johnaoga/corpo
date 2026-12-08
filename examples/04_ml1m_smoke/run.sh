#!/bin/bash
# Full pipeline of the paper on 300 MovieLens-1M users: run every condition, evaluate the slates against the hidden
# true ratings, aggregate, and compute matched-population regret (report/matched_analysis.py).  ~10 min on 4 cores; downloads ML-1M.
set -euo pipefail
cd "$(dirname "$0")/../.."                                  # repository root
CFG=examples/04_ml1m_smoke/ml1m_smoke.yaml
OUT=${OUT:-examples/work_ml1m}
P="--data-dir $OUT/data --results-dir $OUT/results"
W=${WORKERS:-4}
oprec list $P --config $CFG
oprec run $P --config $CFG --n-workers $W                   # results/<study>/<condition_id>/per_user.csv ...
oprec truth-eval $P --config $CFG --workers $W --pessimistic --domains --elicit   # truth_per_user.csv per condition
oprec truth-eval $P --config $CFG --merge                   # -> truth_summary.csv
oprec aggregate $P --config $CFG                            # -> summary.csv
python report/matched_analysis.py --root $OUT/results --out $OUT/matched --col-best v_star --col-chosen v_slate \
       --boot 200 > $OUT/matched.log
python - <<PY
import pandas as pd
r = pd.read_csv("$OUT/matched/regret_matched.csv")
r = r[["operator", "condition", "coverage", "regret_fallback_all", "regret_ref_all", "d_fallback_all_lo", "d_fallback_all_hi"]]
r["change_vs_reference"] = (r.regret_fallback_all / r.regret_ref_all - 1).map("{:+.0%}".format)
print(r.sort_values(["operator", "regret_fallback_all"]).round(4).to_string(index=False))
PY
