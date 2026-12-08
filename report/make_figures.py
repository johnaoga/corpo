"""Figures 9, 10 and 11 of the paper (PDF and PNG) from the analysis tables in report/data/.

  python report/make_figures.py [--data report/data] [--out report/out/figures]
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import paper  # noqa: E402

GREY, PURPLE, ORANGE = "#8c8c8c", "#6a3d9a", "#e66101"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def figure09(d, out):
    """Regret per method on ML-1M (fallback, all users; log scale) with 95% bootstrap intervals."""
    df = paper.figure09_data(d)
    order = ["reference", "B5", "possible", "robust", "plausible", "robust delta=1", "point"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, op in zip(axes, paper.OPS):
        g = df[df.operator == op].set_index("method").loc[order]
        x = np.arange(len(order))
        col = [GREY if m in ("reference", "B5") else PURPLE for m in order]
        ax.bar(x, 100 * g.regret, color=col)
        ax.errorbar(x, 100 * g.regret, yerr=[100 * (g.regret - g.lo).clip(lower=0), 100 * (g.hi - g.regret).clip(lower=0)],
                    fmt="none", ecolor="black", lw=0.8, capsize=2)
        for xi, m in zip(x, order):
            if m not in ("reference", "B5"):
                ax.text(xi, 100 * max(g.loc[m, "regret"], g.loc[m, "hi"]) * 1.12, f"{g.loc[m, 'change']:+.0%}", ha="center", fontsize=7)
        ax.set_yscale("log")
        ax.set_xticks(x, [m.replace("delta=1", "δ=1") for m in order], rotation=40, ha="right")
        ax.set_title(paper.OP_NAME[op])
    axes[0].set_ylabel("regret (%), fallback population")
    save(fig, out, "figure09_regret_ml1m")


def figure10(d, out):
    """plausible as a function of lambda: fallback (all users) and own users; reference and point as lines."""
    df = paper.figure10_data(d)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    for ax, op in zip(axes, paper.OPS):
        g = df[df.operator == op]
        ax.plot(g.plaus_lambda, 100 * g.regret_fallback, "-o", color=PURPLE, ms=3, label="plausible (fallback)")
        ax.plot(g.plaus_lambda, 100 * g.regret_own, "--o", color=PURPLE, ms=3, alpha=0.6, label="plausible (own users)")
        ax.axhline(100 * g.reference.iloc[0], color=GREY, lw=1, label="reference")
        ax.axhline(100 * g.point.iloc[0], color=ORANGE, lw=1, label="point")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("penalty λ"); ax.set_title(paper.OP_NAME[op])
    axes[0].set_ylabel("regret (%)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=4, frameon=False)
    save(fig, out, "figure10_plausible_lambda")


def figure11(d, out, dataset="ml-1m"):
    """Regret (fallback, all users) when every anchor is shifted by -1, 0, +1 star."""
    df = paper.figure11_data(d, dataset)
    df = df[df["shift"] != "noise"].copy()
    df["shift"] = df["shift"].astype(int)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), sharey=True)
    styles = {"point": (ORANGE, "o"), "robust delta=1": (PURPLE, "s"), "robust delta=2": ("#b2abd2", "s"),
              "plausible lambda=1": ("#1b9e77", "^"), "possible delta=1": (GREY, "v")}
    for ax, op in zip(axes, paper.OPS):
        for m, (c, mk) in styles.items():
            g = df[(df.operator == op) & (df.method == m)].sort_values("shift")
            ax.plot(g["shift"], 100 * g.regret, "-", marker=mk, color=c, ms=4, label=m.replace("delta", "δ").replace("lambda", "λ"))
        ax.set_yscale("log"); ax.set_xticks([-1, 0, 1]); ax.set_xlabel("anchor shift (stars)")
        ax.set_title(paper.OP_NAME[op])
    axes[0].set_ylabel("regret (%), fallback")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=5, frameon=False)
    save(fig, out, "figure11_anchor_shift_" + dataset.replace("-", ""))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=paper.DATA)
    ap.add_argument("--out", default=os.path.join(paper.HERE, "out", "figures"))
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    d = paper.Data(a.data)
    figure09(d, a.out)
    figure10(d, a.out)
    figure11(d, a.out)
    figure11(d, a.out, "kuairec")


if __name__ == "__main__":
    main()
