import os

from op_rec_cp.config import ExperimentConfig, load_sweep

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_sweeps_expand_to_expected_counts():
    n = {"A_ablation_ml1m": 66, "B_domain_ml1m": 54, "D_plaus_ml1m": 21, "E_semantics_ml1m": 24, "R1_bias_ml1m": 82}
    for name, k in n.items():
        assert len(load_sweep(os.path.join(ROOT, f"experiments/configs/{name}.yaml")).expand()) == k, name


def test_post_init_keeps_cp_axes_and_normalises_baselines():
    c = ExperimentConfig(method="cp", rate_vars=True, expl_rating_coupling=True, mip_solver="HIGHS")
    assert c.rate_vars and c.expl_rating_coupling and c.mip_solver == "SCIP"
    m = ExperimentConfig(method="mip", rate_vars=True, mip_solver="HIGHS")
    assert m.rate_vars and m.mip_solver == "HIGHS"
    b = ExperimentConfig(method="b1_topn", rate_vars=True, ub_candidate_set=True)
    assert not b.rate_vars and not b.ub_candidate_set
    assert ExperimentConfig().condition_id() == ExperimentConfig(rate_domain="full").condition_id()
