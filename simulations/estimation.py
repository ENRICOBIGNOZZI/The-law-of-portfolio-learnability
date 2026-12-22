"""Section VI. Select c on the training sample and evaluate on population moments."""

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq

from dgp import N

C_GRID = np.logspace(-8, 0, 81)
DIMENSIONS = np.r_[.5, np.arange(1, 41), np.arange(42, 81, 2), 100, 150, 200]


class Ridge:
    """Ridge on the managed returns X with unit target and penalty lambda."""
    def __init__(self, X):
        self.X = X
        self.T = len(X)
        # Diagonalize the smaller matrix. Both have the same positive eigenvalues.
        self.dual = self.T < X.shape[1]
        gram = X @ X.T if self.dual else X.T @ X
        mu, U = eigh(gram / self.T, driver="evd")
        self.mu = np.maximum(mu[::-1], 0)
        self.U = U[:, ::-1]
        self.score = self.U.mean(0) if self.dual else X.mean(0) @ self.U

        # Fit N mu_j = a j^(-b) over the available ranks from 6 to 60.
        j = np.arange(6, min(60, self.T) + 1)
        slope, intercept = np.polyfit(np.log(j), np.log(N * self.mu[j-1]), 1)
        self.a, self.b = np.exp(intercept), -slope
        self.rate = (N * self.T**self.b)**(-1 / (1 + self.b))

    def fit(self, penalties):
        coef = self.U @ (self.score[:, None] / (self.mu[:, None] + penalties))
        return self.X.T @ coef if self.dual else coef

    def plugin(self):
        # With s = D = 3 and N fixed, the pilot penalty scales as T^(-2/3).
        pilot = self.fit(.003 * self.T**(-2/3))
        sigma2 = np.mean((1 - self.X @ pilot)**2)
        # The first ten projections u_j' 1_T enter the bias correction.
        mu = self.mu[:10]
        target = self.T * self.score[:10] if self.dual else self.score[:10] * np.sqrt(self.T / mu)
        norm2 = np.sum((target**2 - sigma2) / mu) / self.T
        if self.b <= 1 or norm2 <= 0:
            return np.nan
        b = self.b
        numerator = 4 * sigma2 * self.a**(1/b) * np.pi * (b - 1)
        return (numerator / (b**3 * np.sin(np.pi / b) * norm2))**(b / (b + 1))

    def profile(self):
        """Invert the effective dimension at each point of Figures 8 and 9."""
        def gap(log_lam, k):
            return np.sum(self.mu / (self.mu + np.exp(log_lam))) - k

        grid = [np.exp(brentq(gap, -80, 5, args=(k,))) for k in DIMENSIONS]
        return self.fit(np.array(grid))


def policies(X):
    """Validation selects c. Both rules refit on all T observations."""
    n = 2 * len(X) // 3
    train = Ridge(X[:n])
    validation = X[n:] @ train.fit(C_GRID * train.rate)
    loss = np.mean((1 - validation)**2, axis=0)
    model = Ridge(X)
    penalties = model.rate * np.array([model.plugin(), C_GRID[loss.argmin()]])
    return model, penalties, model.fit(penalties)


def evaluate(weights, moments):
    """Annualized population Sharpe and the excess SDF loss of each policy."""
    mean, second, p = moments
    r = mean @ weights
    r2 = np.sum(weights * (second @ weights), axis=0)
    return np.sqrt(12) * r / np.sqrt(r2 - r**2), r2 - 2*r + p
