"""The paper's running example (Table 2, Figure 6) through the public API: operator weights and the slate of
every semantics."""
import os

import pandas as pd
import pytest

from op_rec_cp import Recommender

D = os.path.join(os.path.dirname(__file__), "..", "..", "examples", "data", "book_club")
RULES = dict(N=2, M=4, k_nn=2, cat_upper_frac=0.5, diversity=False, eta=0.3, eta_rate=4.0)
PAT_PER = {"The Silent Patient", "Persepolis"}
FND_PER = {"Foundation", "Persepolis"}


@pytest.fixture(scope="module")
def data():
    return (pd.read_csv(os.path.join(D, "ratings.csv")), pd.read_csv(os.path.join(D, "items.csv")),
            pd.read_csv(os.path.join(D, "anchors.csv")))


def slate(data, semantics, **kw):
    r, i, a = data
    rec = Recommender("cf", semantics, **kw, **RULES).fit(r, i, anchors=a)
    out = rec.recommend(users=["Chloe"])
    return set(out.item), rec.info.iloc[0].status


def test_operator_weights(data):
    r, i, a = data
    rec = Recommender("cf", "reference", **RULES).fit(r, i)
    W, k = rec.operator.W.toarray(), list(rec.ds.item_ids).index
    for (j, c), w in {("Dune", "Foundation"): 0.51, ("Dune", "Hyperion"): 0.50,
                      ("Gone Girl", "The Silent Patient"): 0.46, ("Maus", "Persepolis"): 0.44}.items():
        assert W[k(j), k(c)] == pytest.approx(w, abs=0.005)


@pytest.mark.parametrize("semantics,kw,expected", [
    ("reference", {}, PAT_PER),
    ("point", {}, FND_PER),                          # anchor 4 -> imputes r = 4
    ("possible", {}, PAT_PER),
    ("robust", {}, PAT_PER),                         # W >= 0: imputes r = 1 (Theorem 6.4)
    ("plausible", {"plaus_lambda": 1.0}, PAT_PER),   # lambda < 1.84
    ("plausible", {"plaus_lambda": 3.0}, FND_PER),   # lambda > 1.84 (Proposition 6.2b)
    ("robust", {"delta": 0.5}, FND_PER),             # robust with a one-value domain is point
])
def test_semantics(data, semantics, kw, expected):
    s, st = slate(data, semantics, **kw)
    assert st == "OPTIMAL" and s == expected


def test_necessary_is_empty(data):
    s, st = slate(data, "necessary")
    assert st == "INFEASIBLE" and not s


def test_cli_recommend(tmp_path):
    from op_rec_cp.cli import main
    out = tmp_path / "slates.csv"
    main(["recommend", "--ratings", os.path.join(D, "ratings.csv"), "--items", os.path.join(D, "items.csv"),
          "--anchors", os.path.join(D, "anchors.csv"), "--semantics", "point", "-N", "2", "-M", "4",
          "--users", "Chloe", "--set", "k_nn=2", "diversity=false", "eta_rate=4", "--out", str(out)])
    assert set(pd.read_csv(out).item) == FND_PER
