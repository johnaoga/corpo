import glob, os, sys
import pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 40)
R = sys.argv[1]
def load(n):
    p = os.path.join(R, n, "summary.csv")
    return pd.read_csv(p) if os.path.exists(p) else None
def show(n, cols, keys, filt=None):
    d = load(n)
    if d is None: print(f"## {n}: missing"); return
    if filt is not None: d = d[filt(d)]
    keys = [k for k in keys if "cfg_" + k in d]
    out = d[["cfg_" + k for k in keys] + [c for c in cols if c in d]].copy()
    out.columns = [c.replace("cfg_", "") for c in out.columns]
    out = out.sort_values(keys)
    print(f"## {n} ({len(d)} conds)"); print(out.round(3).to_string(index=False)); print()
base = ["pct_infeasible", "pct_timeout", "ndcg_at_n", "ndcg_at_n_all", "solve_time_ms_mean", "n_active_rate_mean"]
for p in sorted(glob.glob(os.path.join(R, "*", "truth_summary.csv"))):
    d = pd.read_csv(p)
    keys = [k for k in ["cfg_dataset", "cfg_method", "cfg_operator", "cfg_rate_scope", "cfg_rate_delta", "cfg_rate_budget", "cfg_plaus_lambda", "cfg_semantics", "cfg_optimality"] if k in d]
    cols = [c for c in ["n_users", "truth_known_mean", "overlap_true_mean", "spo_norm_regret", "spo_norm_pess_regret", "pess_differs_mean", "dom_contained_mean", "dom_width_ratio_mean", "pdom_contained_mean", "el_pct_certifiable", "el_q_exact_mean", "el_q_greedy_mean"] if c in d]
    o = d[keys + cols].sort_values(keys).copy(); o.columns = [c.replace("cfg_", "") for c in o.columns]
    print(f"## TRUTH {os.path.basename(os.path.dirname(p))}"); print(o.round(3).to_string(index=False)); print()
for p in sorted(glob.glob(os.path.join(R, "*", "mzn_summary.csv"))):
    print("## MZN", p); print(pd.read_csv(p).round(3).to_string(index=False)); print()
c = os.path.join(R, "B_calibration", "calibration.csv")
if os.path.exists(c): print("## CALIBRATION"); print(pd.read_csv(c).round(3).to_string(index=False))
