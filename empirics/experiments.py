"""Empirical exhibits in paper order. All dates below index realized payoffs."""

import numpy as np
import pandas as pd

from estimation import (FOURIER_GRID, PENALTIES, WINDOWS, Ridge, comparison,
                        cv_path, paired_payoffs, sdf_loss, sharpe)

KERNELS = ["Linear", "Quadratic", "Gaussian", "Matérn 3/2", "ReLU NTK"]
KEYS = ["linear", "quadratic", "gaussian", "matern", "ntk"]


def load_gram(folder, name, months=719):
    """Expand each lower triangle to a symmetric matrix of managed returns."""
    with np.load(folder / f"{name}.npz") as data:
        lower = data["gram"]
    i, j = np.tril_indices(months)
    G = np.empty((len(lower), months, months))
    G[:, i, j] = G[:, j, i] = lower
    return G


def spectrum(folder):
    """Supplementary spectrum at the middle scale ell_0 through January 2022."""
    for name in ["gaussian", "matern"]:
        G = load_gram(folder, name)[5, :708, :708]
        mu = np.linalg.eigvalsh(G / len(G))[::-1]
        yield mu / mu.sum()


def windows(folder, calendar):
    """Table I and Figure 11. The common sample starts in February 1978."""
    gross = pd.read_csv(folder / "gross.csv", index_col="date", parse_dates=True)
    dates = calendar.index[180:]
    if not dates.equals(gross.index):
        raise ValueError("Exposure dates differ from the Table I sample")
    table = {}
    curves = []
    for key, name in zip(KEYS, KERNELS):
        print(f"  {name}", flush=True)
        grams = load_gram(folder, key)
        counts = calendar.N.to_numpy()
        fitted = np.column_stack([comparison(grams, counts, w) for w in WINDOWS])
        table[name, "SR"] = sharpe(fitted)
        table[name, "Loss"] = sdf_loss(fitted)
        # One ex post change of units. Both Table I statistics are scale invariant.
        excess = fitted[:, 0] / gross[key].mean()
        curves.append(np.log1p(excess / (1 + calendar.rf.loc[dates].to_numpy())).cumsum())
    index = ["Expanding CV", "Expanding plug-in", "Initial c0",
             "20 months CV", "20 months plug-in", "60 months CV", "60 months plug-in"]
    paths = np.vstack([np.zeros(len(KEYS)), np.column_stack(curves)])
    return pd.DataFrame(table, index=index), paths


def disjoint(folder):
    """Table II. Compute a Sharpe ratio within each split before averaging."""
    with np.load(folder / "transfer.npz") as data:
        returns = data["returns"]  # months, partitions, estimation sizes, investment sizes
    scores = sharpe(returns)
    table = pd.DataFrame(scores.mean(axis=0), index=[50, 100, 250, 500, 1000],
                         columns=[50, 500, 1000])
    table.loc["Gain"] = table.loc[1000] - table.loc[50]
    return table


def fourier(folder):
    """Table III and Figures 12–13. P increases by 1,000 common draws per step."""
    with np.load(folder / "fourier.npz") as data:
        ratios = np.column_stack([sharpe(data[k]) for k in ["gaussian", "matern"]])
        mse = np.column_stack([data[k+"_mse"].mean(0) for k in ["gaussian", "matern"]])
    return pd.DataFrame(ratios, index=np.arange(1000, 24001, 1000),
                        columns=KERNELS[2:4]), np.sqrt(mse)


def profile(model, cross, grid):
    """One year of test returns for each value of sample effective complexity."""
    c = model.complexity(grid)
    y = sharpe(model.payoffs(cross, grid))
    return c[::-1], y[::-1]


def common_grid(curves):
    """A piecewise linear mean peaks at a knot on the common support."""
    low = max(c[0] for c, _ in curves)
    high = min(c[-1] for c, _ in curves)
    knots = np.unique(np.concatenate([c for c, _ in curves] + [[.5]]))
    return knots[(knots >= low) & (knots <= high)]


def mean_profile(curves, x):
    return np.mean([np.interp(x, c, sr) for c, sr in curves], axis=0)


def profile_inputs(folder, key):
    """Figures 14–15 and Tables IV–V use 12,000 draws for the two Fourier kernels."""
    if key in ("gaussian", "matern"):
        return load_gram(folder, key + "_12000"), FOURIER_GRID
    return load_gram(folder, key), PENALTIES


def annual_fits(folder, counts):
    """Reuse the expanding-window fits for Figures 14–15 and the ranks in Table V."""
    curves, returns = {}, {}
    for key, name in zip(KEYS, KERNELS):
        grams, grid = profile_inputs(folder, key)
        annual, monthly = [], []
        for _, _, lam, model, cross in cv_path(grams):
            # A Sharpe profile needs a full year. Table V also uses the last 11 months.
            if key != "linear" and len(cross) == 12:
                annual.append(profile(model, cross, grid))
            if key != "ntk":
                monthly.append(paired_payoffs(model, cross, lam, counts))
        if annual:
            curves[name] = annual
        if monthly:
            returns[key] = np.concatenate(monthly)
    return curves, returns


def complexity(curves):
    """Figures 14–15. Compare the four kernels at the same complexity values."""
    year = {name: series[2002 - 1973] for name, series in curves.items()}
    grid = common_grid([curve for series in curves.values() for curve in series])
    mean = {name: (grid, mean_profile(series, grid)) for name, series in curves.items()}
    detail = {k: [x[y.argmax()], y.max(), np.interp(.5, x, y), y[-1]]
              for k, (x, y) in mean.items()}
    summary = pd.DataFrame(detail, index=["Peak C", "Peak SR", "SR at C=.5", "SR at C=1"]).T
    return year, mean, summary


def window_peaks(folder):
    """Table IV. Compare rolling and expanding windows at fixed scales and test dates."""
    windows = [*range(60, 361, 60), "Expanding"]
    peaks = {}
    for key, name in zip(KEYS, KERNELS):
        grams, grid = profile_inputs(folder, key)
        G = grams[len(grams)//2]
        peaks[name] = []
        for window in windows:
            curves = []
            for t in range(360, 708, 12):
                start = 0 if window == "Expanding" else t - window
                model = Ridge(G[start:t, start:t])
                curves.append(profile(model, G[t:t+12, start:t], grid))
            c = common_grid(curves)
            sr = mean_profile(curves, c)
            peaks[name].append(c[sr.argmax()])
    return pd.DataFrame(peaks, index=pd.Index(windows, name="Training window (months)"))


def whitening(folder, returns):
    """Table V reports the CV payoffs (first column) for both input sets."""
    rows = []
    with np.load(folder / "whitening.npz") as data:
        for key in KEYS:
            raw = data["ntk_ranks"] if key == "ntk" else returns[key]
            rows.append(sharpe(np.column_stack([raw[:, 0], data[key][:, 0]])))
    columns = ["Ranks only", "Augmented inputs"]
    return pd.DataFrame(rows, index=KERNELS, columns=columns)
