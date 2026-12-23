"""Reproduce the Monte Carlo figures and reported statistics in Section VI."""

import argparse
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

import figures
from estimation import DIMENSIONS
from rebuild import INDEPENDENT, PREFIXES, PROFILES, SHORT

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs/simulations"


def observations(folder, name, horizons):
    """Check that the requested trials cover the full grid of the exhibit."""
    path = folder / f"{name}.csv.gz"
    data = pd.read_csv(path, float_precision="round_trip")
    archived = folder.resolve() == INPUTS.resolve()
    n = 100 if archived else data.trial.nunique()
    if not 1 <= n <= 100:
        raise ValueError("Expected 1 to 100 trials")

    grid = {"T": horizons, "trial": range(1, n + 1)}
    if name == "profiles":
        grid["dimension"] = DIMENSIONS
    actual = data.set_index(list(grid), verify_integrity=True)
    expected = pd.MultiIndex.from_product(grid.values())
    if not actual.index.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Incomplete grid in {path}")

    # Even a single regenerated trial can be checked against its original draws.
    if not archived:
        original = pd.read_csv(INPUTS / path.name, float_precision="round_trip")
        reference = original.set_index(list(grid)).loc[actual.index]
        pd.testing.assert_frame_equal(actual, reference, atol=1e-7, rtol=1e-7)
        print(f"{name}  {len(data):,} rows match the archived trials")
    return data


def check_paper(means, peaks):
    """Use the printed precision of the Sharpe ratios and the four grid maxima."""
    archive = ROOT / "paper/portfolio.zip"
    if not archive.is_file():
        print("Skipping Section VI manuscript checks (local archive unavailable).")
        return
    with ZipFile(archive) as source:
        text = " ".join(source.read("DGP.tex").decode().split())
    frontier = re.search(r"population Sharpe ratio is (\d+\.\d+)", text)
    terminal = re.search(r"annualized Sharpe ratio is (\d+\.\d+) for validation and (\d+\.\d+)", text)
    dimensions = re.search(r"grid maxima of the mean curves at ([\d, and]+) directions", text)
    printed = [frontier[1], terminal[1], terminal[2]]
    last = means.loc[10000]
    computed = [last.frontier, last.validation, last.plugin]
    np.testing.assert_array_equal([f"{x:.3f}" for x in computed], printed)
    np.testing.assert_array_equal(peaks, [int(k) for k in re.findall(r"\d+", dimensions[1])])
    print("Section VI  3 Sharpe ratios and 4 peak dimensions match the paper")


def run(inputs, results):
    results.mkdir(parents=True, exist_ok=True)
    data = observations(inputs, "trials", SHORT + PREFIXES + INDEPENDENT)
    profiles = observations(inputs, "profiles", PROFILES)
    n = data.trial.nunique()
    if profiles.trial.nunique() != n:
        raise ValueError("Trial counts differ between returns and profiles")

    frontier, = data.sharpe_star.unique()
    for rule in ("plugin", "validation"):
        data["sharpe_gap_" + rule] = frontier - data["sharpe_" + rule]
    long = data[data["T"] >= 1500]

    # Figures 5–7 and 10. Only trials with a defined plug-in enter its mean.
    means = data.groupby("T").agg(
        validation=("sharpe_validation", "mean"), plugin=("sharpe_plugin", "mean"),
        available=("sharpe_plugin", "count"), frontier=("sharpe_star", "first"))
    means.to_csv(results / "sharpe.csv")

    # Figures 8–9. Maximize the mean profile over dimensions for each horizon.
    scores = profiles.groupby(["T", "dimension"]).sharpe
    summary = pd.DataFrame({"mean": scores.mean(), "p025": scores.quantile(.025),
                            "p975": scores.quantile(.975)}).reset_index()
    peaks = summary.groupby("T")["mean"].idxmax()
    summary["peak"] = summary.index.isin(peaks)
    summary.to_csv(results / "profiles.csv", index=False)
    if n == 100:
        check_paper(means, summary.loc[peaks, "dimension"])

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
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--results", type=Path, default=ROOT / "results/simulations")
    args = parser.parse_args()
    run(args.inputs, args.results)
