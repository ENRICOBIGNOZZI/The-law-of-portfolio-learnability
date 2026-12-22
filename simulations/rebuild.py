"""Simulate the 47 horizons in Section VI. Each trial can be resumed separately."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dgp import basis, frequencies, managed, population, sample
from estimation import DIMENSIONS, evaluate, policies

ROOT = Path(__file__).resolve().parents[1]
SHORT = [20, 30, 40, 50, 60, 75, 90, 100, 125, 150, 175, 200, 250, 300,
         375, 450, 550, 675, 800, 1000, 1200, 1350]
PREFIXES = [1625, 1750, 1900, 2050, 2400, 2600, 2800, 3050, 3600, 3900,
            4250, 4600, 5400, 5900, 6400, 6950, 8100, 8700, 9350]
PROFILES = [3300, 5000, 7500, 10000]
INDEPENDENT = [1500, 2200] + PROFILES


def history(trial, X, Q, moments):
    """The shorter horizons outside the six independent samples use common prefixes."""
    length = len(X)
    projected = X @ Q
    horizons = SHORT + PREFIXES + [length] if length == 10000 else [length]
    p = moments[2]
    rows, curves = [], []
    for T in horizons:
        model, penalties, weights = policies(projected[:T])
        # Check both ridge equations in the original 10,000 coordinates.
        W = Q @ weights
        error = X[:T].T @ (X[:T] @ W - 1) / T + W * penalties
        relative = np.linalg.norm(error, axis=0) / np.linalg.norm(X[:T].mean(axis=0))
        # A nonpositive corrected norm leaves the plug-in undefined for some trials.
        checked = relative[np.isfinite(penalties)]
        if not np.isfinite(penalties[1]) or not np.all(checked <= 1e-8):
            raise ArithmeticError(f"Ridge residual at T={T}, trial {trial}: {relative}")

        sr, loss = evaluate(weights, moments)
        row = dict(T=T, trial=trial, sharpe_star=np.sqrt(12*p/(1-p)),
                   sharpe_plugin=sr[0], sharpe_validation=sr[1])
        if T >= 1500:
            row.update(loss_plugin=loss[0], loss_validation=loss[1])
        rows.append(row)
        if T in PROFILES:
            sharpe, _ = evaluate(model.profile(), moments)
            curves.append(pd.DataFrame(dict(T=T, trial=trial, dimension=DIMENSIONS, sharpe=sharpe)))
    return rows, curves


def rebuild(trials, dest):
    cache = dest / "trials"
    cache.mkdir(parents=True, exist_ok=True)
    missing = [i for i in range(1, trials + 1)
               if not (cache / f"{i:03}.csv").exists()
               or not (cache / f"{i:03}_profiles.csv").exists()]
    if missing:
        print("Computing the Fourier basis and population moments", flush=True)
        omega = frequencies()
        Q = basis(omega)
        moments = population(omega, Q)

    for i in missing:
        rows, curves = [], []
        for T in INDEPENDENT:
            print(f"Trial {i}, T={T}", flush=True)
            Z, R = sample(T, i)
            results, paths = history(i, managed(Z, R, omega), Q, moments)
            rows.extend(results)
            curves.extend(paths)
        # A partial write must never count as a completed trial on the next run.
        for suffix, data in [("_profiles", pd.concat(curves)), ("", pd.DataFrame(rows))]:
            path = cache / f"{i:03}{suffix}.csv"
            temp = path.with_suffix(".tmp")
            data.to_csv(temp, index=False)
            temp.replace(path)

    for name, suffix in [("trials", ""), ("profiles", "_profiles")]:
        parts = [pd.read_csv(cache / f"{i:03}{suffix}.csv", float_precision="round_trip")
                 for i in range(1, trials + 1)]
        data = pd.concat(parts).sort_values(["T", "trial"], kind="stable")
        data.to_csv(dest / f"{name}.csv.gz", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100, choices=range(1, 101), metavar="1–100")
    args = parser.parse_args()
    rebuild(args.trials, ROOT / "scratch/simulations")
