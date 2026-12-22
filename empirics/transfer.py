"""Table II. Estimate on one set of stocks and invest in a disjoint set."""

import numpy as np

from estimation import PENALTIES, Ridge, choose
from features import initial_draws
from panel import month

ESTIMATION = [50, 100, 250, 500, 1000]
INVESTMENT = [50, 500, 1000]
SEEDS = np.r_[np.arange(1928143, 1928148), 1928143 + 10000019*np.arange(1, 16)]


def split(ids):
    """SplitMix64 assigns each permanent stock ID to the same pool every month."""
    z = ids.astype("uint64")[None, :] + SEEDS.astype("uint64")[:, None]
    z = (z ^ (z >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    z = (z ^ (z >> 27)) * np.uint64(0x94d049bb133111eb)
    z ^= z >> 31
    order = np.argsort(z, axis=1)
    count = (z < np.uint64(3 * 2**64 // 5)).sum(axis=1)
    if count.min() < 1000:
        raise ValueError("Too few estimation stocks")
    return order[:, :1000], order[:, -1:-1001:-1], len(ids) - count


def transfer(panel, ell):
    """At each annual refit, use a 60-month training window and 60 prior validation returns."""
    omega, phase, _ = initial_draws(False)
    omega, phase = omega.astype("f"), phase.astype("f")
    size = len(SEEDS) * len(ESTIMATION)
    history = np.empty((size, 60, 3000))
    validation = np.empty((size, 60, len(PENALTIES)))
    returns = []
    # Formation begins in January 1973. The first held-out payoff is February 1983.
    for t in range(120, 719):
        if t % 12 == 0 and t >= 180:
            training = np.roll(history, -(t % 60), axis=1)
            paths, coefficients = [], []
            for i, X in enumerate(training):
                model = Ridge(X @ X.T)
                weights = model.dual(PENALTIES)
                paths.append(weights)
                if t >= 240:
                    _, k = choose(validation[i, :, None, :])
                    coefficients.append(X.T @ weights[:, k])
            paths = np.stack(paths)
            if t >= 240:
                coefficients = np.stack(coefficients)

        Z, R, ids = month(panel, t)
        train, test, available = split(ids)
        phi = np.cos((Z @ omega) / float(ell) + phase).astype(float) * np.sqrt(2 / 3000)
        # One row per partition and estimation size. Ranks use the full universe.
        weights = np.zeros((len(SEEDS), len(ESTIMATION), len(ids)))
        for j, n in enumerate(ESTIMATION):
            stocks = train[:, :n]
            weights[np.arange(len(SEEDS))[:, None], j, stocks] = R[stocks] / n
        X = weights.reshape(size, -1) @ phi
        history[:, t % 60] = X
        if t >= 180:
            cross = X[:, None, :] @ training.transpose(0, 2, 1)
            validation[:, t % 60] = (cross @ paths)[:, 0]
        if t >= 240:
            if available.min() < max(INVESTMENT):
                raise ValueError("Too few investment stocks")
            scores = (coefficients @ phi.T).reshape(len(SEEDS), len(ESTIMATION), -1)
            held = np.take_along_axis(scores, test[:, None, :], axis=2)
            total = (held * R[test][:, None, :]).cumsum(axis=2)
            returns.append(total[:, :, np.array(INVESTMENT) - 1] / INVESTMENT)
    return np.stack(returns)
