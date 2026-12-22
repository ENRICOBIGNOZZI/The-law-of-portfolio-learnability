"""Reproduce the Monte Carlo figures and reported statistics in Section VI."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import figures
from estimation import DIMENSIONS
from rebuild import INDEPENDENT, PREFIXES, PROFILES, SHORT

ROOT = Path(__file__).resolve().parents[1]


def run(inputs, results):
    results.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(inputs / "trials.csv.gz", float_precision="round_trip")
    profiles = pd.read_csv(inputs / "profiles.csv.gz", float_precision="round_trip")
    n = data.trial.nunique()
    expected = pd.MultiIndex.from_product([SHORT + PREFIXES + INDEPENDENT, range(1, n+1)])
    observed = data.set_index(["T", "trial"], verify_integrity=True).index
    if not observed.sort_values().equals(expected.sort_values()):
        raise ValueError("Expected one observation per trial at each of 47 horizons")
    expected = pd.MultiIndex.from_product([PROFILES, range(1, n+1), DIMENSIONS])
    observed = profiles.set_index(["T", "trial", "dimension"], verify_integrity=True).index
    if not observed.sort_values().equals(expected.sort_values()):
        raise ValueError("Incomplete dimension profiles")

    frontier, = data.sharpe_star.unique()
    for rule in ("plugin", "validation"):
        data["sharpe_gap_" + rule] = frontier - data["sharpe_" + rule]
    long = data[data["T"] >= 1500]
    scores = profiles.groupby(["T", "dimension"]).sharpe
    summary = pd.DataFrame({"mean": scores.mean(), "p025": scores.quantile(.025),
                            "p975": scores.quantile(.975)}).reset_index()
    peaks = summary.groupby("T")["mean"].idxmax()
    summary["peak"] = summary.index.isin(peaks)
    summary.to_csv(results / "profiles.csv", index=False)
    means = data.groupby("T").agg(
        validation=("sharpe_validation", "mean"), plugin=("sharpe_plugin", "mean"),
        available=("sharpe_plugin", "count"), frontier=("sharpe_star", "first"))
    means.to_csv(results / "sharpe.csv")

    if n == 100:
        np.testing.assert_array_equal(summary.loc[peaks, "dimension"], [22, 25, 28, 30])
        np.testing.assert_allclose([frontier, means.validation[10000], means.plugin[10000]],
                                   [1.113, 1.098, 1.100], rtol=0, atol=.0005)

    plots = {
        "sharpe_vs_T_N": figures.sharpe(data, frontier),
        "loss_gap_vs_T_N": figures.gap(long, "loss"),
        "sharpe_gap_vs_T_N": figures.gap(long, "sharpe_gap"),
        "sharpe_vs_complexity_T2500_N30": figures.profile(summary, frontier, True),
        "sharpe_vs_effective_dimension_N30": figures.profile(summary, frontier, False),
        "mu_vs_sigma_N30": figures.frontier_lines(data, frontier),
    }
    for name, plot in plots.items():
        plot.savefig(results / f"{name}.pdf", metadata={"CreationDate": None})
        figures.plt.close(plot)
    print(f"Figures 5–10 from {n} trials per horizon written to {results}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs/simulations")
    parser.add_argument("--results", type=Path, default=ROOT / "results/simulations")
    args = parser.parse_args()
    run(args.inputs, args.results)
