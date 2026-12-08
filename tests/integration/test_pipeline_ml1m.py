import os

import pytest

from op_rec_cp.config import ExperimentConfig
from op_rec_cp.run import run_condition

pytestmark = pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1")
REQUIRED = {"precision_at_n", "recall_at_n", "ndcg_at_n", "intra_list_diversity", "catalogue_coverage",
            "provider_exposure_dev", "pct_dominance_satisfied", "solve_time_ms_mean", "pct_infeasible"}


def test_pipeline_ml1m_100_users(tmp_path):
    # NOTE: with the UB-based candidate set (ub_candidate_set=True) the CF combined model is ~80%
    # infeasible on ML-1M (UB-ranked items have no explanation support) -- a genuine result reported
    # in the ablation, so this smoke test uses the fixed-score candidate set.
    cfg = ExperimentConfig(dataset="ml-1m", max_users=100, out_dir=str(tmp_path), name="it",
                           data_dir=os.environ.get("OPREC_DATA", "data"), ub_candidate_set=False)
    m = run_condition(cfg, n_workers=int(os.environ.get("OPREC_WORKERS", "4")))
    assert REQUIRED <= set(m)
    assert m["pct_infeasible"] < 50
