"""Reproduce the empirical section with python empirics/run.py."""

import os

# Small annual eigenproblems are faster with one BLAS thread.
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[variable] = "1"

import argparse
from pathlib import Path

import pandas as pd

import experiments
import figures

ROOT = Path(__file__).resolve().parents[1]


def run(inputs, results):
    results.mkdir(parents=True, exist_ok=True)
    calendar = pd.read_csv(inputs / "calendar.csv", parse_dates=["date"], index_col="date")
    expected = pd.date_range("1963-02-28", "2022-12-31", freq="ME")
    if not calendar.index.equals(expected):
        raise ValueError("Expected 719 monthly payoffs from February 1963 to December 2022")

    print("Table I, Figure 11 and supplementary spectrum", flush=True)
    figures.spectrum(results, experiments.spectrum(inputs))
    windows, returns = experiments.windows(inputs, calendar)
    windows.to_csv(results / "table_I.csv")
    figures.returns(results, calendar.index[179:].date, returns)

    print("Tables II–III and Figures 12–13", flush=True)
    experiments.disjoint(inputs).to_csv(results / "table_II.csv")
    ratios, errors = experiments.fourier(inputs)
    ratios.to_csv(results / "table_III.csv")
    figures.fourier(results, ratios.to_numpy(), errors)

    print("Figures 14–15 and Table IV", flush=True)
    curves, ranks = experiments.annual_fits(inputs, calendar.N.to_numpy())
    year, mean, peaks = experiments.complexity(curves)
    figures.complexity(results, year, "annual_2002")
    figures.complexity(results, mean, "mean_annual")
    peaks.to_csv(results / "figure_16.csv")
    experiments.window_peaks(inputs).to_csv(results / "table_IV.csv")

    print("Table V", flush=True)
    experiments.whitening(inputs, ranks).to_csv(results / "table_V.csv")
    print(f"Results written to {results}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "inputs")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    run(args.inputs, args.results)
