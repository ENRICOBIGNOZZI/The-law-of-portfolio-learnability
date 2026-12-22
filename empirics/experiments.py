"""Empirical exhibits in paper order. All dates below index realized payoffs."""

import numpy as np
import pandas as pd

from estimation import (FOURIER_GRID, PENALTIES, WINDOWS, Ridge, comparison,
                        cv_path, cv_returns, sdf_loss, sharpe)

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
    """Figure 11. The middle scale is ell_0; the spectrum ends in January 2022."""
    for name in ["gaussian", "matern"]:
        G = load_gram(folder, name)[5, :708, :708]
        mu = np.linalg.eigvalsh(G / len(G))[::-1]
        yield mu / mu.sum()


def windows(folder, calendar):
    """Table I and Figure 12. The common sample starts in February 1978."""
    gross = pd.read_csv(folder / "gross.csv", index_col="date", parse_dates=True)
    dates = calendar.index[180:]
    if not dates.equals(gross.index):
        raise ValueError("Exposure dates differ from the Table I sample")
    table = {}
    curves = []
    for key, name in zip(KEYS, KERNELS):
        print(f"  {name}", flush=True)
        grams = load_gram(folder, key)
        returns = []
        for window in WINDOWS:
            fits = comparison(grams, calendar.N.to_numpy(), window)
            returns.append(np.vstack([r for _, _, _, r in fits]))
        fitted = np.column_stack(returns)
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
    """Table III and Figures 13–14. P increases by 1,000 common draws per step."""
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


def complexity(folder):
    """Figures 15–16 and Table IV. Keep the two sets of test years distinct."""
    year, annual, peaks = {}, {}, {}
    lengths = range(60, 361, 60)
    for key, name in zip(KEYS, KERNELS):
        fourier_kernel = key in ("gaussian", "matern")
        grams = load_gram(folder, key + "_12000" if fourier_kernel else key)
        grid = FOURIER_GRID if fourier_kernel else PENALTIES
        if key != "linear":
            # Use the CV length scale at each January fit, then vary lambda.
            curves = [profile(m, x, grid) for t, _, _, m, x in cv_path(grams[:, :708, :708])]
            year[name] = curves[2002 - 1973]
            annual[name] = curves

        # Fixed length scale, same 29 test years for all training windows.
        G = grams[len(grams)//2]
        peaks[name] = []
        for T in lengths:
            curves = []
            for t in range(360, 708, 12):
                model = Ridge(G[t-T:t, t-T:t])
                curves.append(profile(model, G[t:t+12, t-T:t], grid))
            c = common_grid(curves)
            sr = mean_profile(curves, c)
            peaks[name].append(c[sr.argmax()])
    # Figure 16 compares all four kernels at the same complexity values.
    grid = common_grid([curve for series in annual.values() for curve in series])
    mean = {name: (grid, mean_profile(series, grid)) for name, series in annual.items()}
    detail = {k: [x[y.argmax()], y.max(), np.interp(.5, x, y), y[-1]]
              for k, (x, y) in mean.items()}
    summary = pd.DataFrame(detail, index=["Peak C", "Peak SR", "SR at C=.5", "SR at C=1"]).T
    return year, mean, summary, pd.DataFrame(peaks, index=lengths)


def whitening(folder):
    """Table V. Both NTKs here have 12,000 features. Compute gains before rounding."""
    rows = []
    with np.load(folder / "whitening.npz") as data:
        for key in KEYS:
            if key == "ntk":
                raw = data["ntk_ranks"]
            else:
                suffix = "_12000" if key in ("gaussian", "matern") else ""
                raw = cv_returns(load_gram(folder, key + suffix))
            ranks = sharpe(raw)
            joint = sharpe(data[key])
            rows.append([ranks, joint, joint - ranks])
    return pd.DataFrame(rows, index=KERNELS, columns=["Ranks", "Ranks and whitened ranks", "Gain"])
