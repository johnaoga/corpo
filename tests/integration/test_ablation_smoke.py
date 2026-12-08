import os

import pandas as pd
import pytest
import yaml

from op_rec_cp.run import main

pytestmark = pytest.mark.skipif(os.environ.get("RUN_INTEGRATION") != "1", reason="set RUN_INTEGRATION=1")


def test_ablation_2x2(tmp_path):
    cfgp = tmp_path / "smoke.yaml"
    cfgp.write_text(yaml.safe_dump({
        "name": "smoke",
        "base": {"dataset": "ml-1m", "max_users": 50, "out_dir": str(tmp_path / "res"),
                 "data_dir": os.environ.get("OPREC_DATA", "data"), "time_limit_s": 10},
        "sweep": {"rate_vars": [True, False], "operator": ["cf", "mf"]}}))
    main(["--config", str(cfgp), "--n-workers", os.environ.get("OPREC_WORKERS", "4")])
    main(["--config", str(cfgp), "--aggregate"])
    df = pd.read_csv(tmp_path / "res" / "smoke" / "summary.csv")
    assert len(df) == 4
    assert set(zip(df.cfg_rate_vars, df.cfg_operator)) == {(True, "cf"), (False, "cf"), (True, "mf"), (False, "mf")}
