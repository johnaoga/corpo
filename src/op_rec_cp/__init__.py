"""op-rec-cp: constrained operator-based recommendation under partial observability.

Companion code of J. Aoga, "Constrained Operator-Based Recommendation under Partial Observability" (2026).

Public API:
    Recommender, recommend, SEMANTICS        high-level selection on your own data (op_rec_cp.api)
    ExperimentConfig, load_sweep, make_config  experiment configuration (op_rec_cp.config)
    build_dataset, Dataset                   datasets of the paper and `csv:<path>` (op_rec_cp.data)
    CFOperator, MFOperator, EASEOperator     the three operators W of the experiments (op_rec_cp.operators)
"""
__version__ = "1.0.0"

from .api import SEMANTICS, AnchorTable, Recommender, recommend, semantics_config  # noqa: E402
from .config import ExperimentConfig, load_sweep, make_config  # noqa: E402
from .data import Dataset, build_dataset  # noqa: E402
from .operators import CFOperator, EASEOperator, MFOperator  # noqa: E402

__all__ = ["Recommender", "recommend", "SEMANTICS", "semantics_config", "AnchorTable", "ExperimentConfig",
           "load_sweep", "make_config", "Dataset", "build_dataset", "CFOperator", "MFOperator", "EASEOperator",
           "__version__"]
