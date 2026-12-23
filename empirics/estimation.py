"""Portfolio ridge regression and annual validation (Appendix E)."""

import numpy as np
from scipy.linalg import eigh

PENALTIES = np.r_[0., np.logspace(-20, 12, 260)]
# Only the Fourier complexity plots extend the grid towards zero.
FOURIER_GRID = np.r_[0., np.logspace(-30, -20, 82)[:-1], PENALTIES[1:]]
WINDOWS = (None, 20, 60)  # None denotes an expanding window.


def sharpe(returns):
    """Annualized sample Sharpe ratio. Axis zero always indexes months."""
    return np.sqrt(12) * returns.mean(axis=0) / returns.std(axis=0, ddof=1)


def sdf_loss(returns):
    """Minimize the mean squared SDF over one nonnegative multiplier per column."""
    energy = (returns**2).sum(axis=0)
    eta = np.divide(returns.sum(axis=0).clip(min=0), energy,
                    out=np.zeros_like(energy), where=energy > 0)
    return ((1 - eta * returns)**2).mean(axis=0)


def choose(payoffs):
    """Columns are ordered by length scale, then penalty. See Appendix E.2."""
    # For positive means lower optimized loss is equivalent to higher Sharpe.
    # All nonpositive means tie at loss one, so signed Sharpe also breaks that tie.
    scores = sharpe(payoffs)
    tied = scores >= scores.max() - 1e-10
    band = np.flatnonzero(tied.any(axis=1))[0]
    penalty = np.flatnonzero(tied[band])[-1]
    return band, penalty


class Ridge:
    """One training window. G[s,t] is the inner product of X_{N,s} and X_{N,t}."""

    def __init__(self, G):
        self.T = len(G)
        mu, U = eigh(G / self.T, driver="evd")
        keep = mu > self.T * np.finfo(float).eps * mu[-1]
        self.mu = mu[keep][::-1]
        self.U = U[:, keep][:, ::-1]
        self.u = self.U.sum(axis=0)  # u_j' 1_T
        self.null = np.sum(U[:, ~keep].sum(axis=0)**2)

    def payoffs(self, cross, penalties):
        """Out-of-sample payoffs for each lambda. At zero use the pseudoinverse."""
        loadings = (cross @ self.U) * (self.u / self.T)
        return loadings @ (1 / (self.mu[:, None] + np.atleast_1d(penalties)))

    def dual(self, penalties):
        """Dual coefficients for evaluating the fitted policy on individual stocks."""
        return self.U @ ((self.u / self.T)[:, None] / (self.mu[:, None] + np.atleast_1d(penalties)))

    def complexity(self, penalties):
        """Sample effective dimension divided by T, equation (6)."""
        mu = self.mu[:, None]
        return (mu / (mu + penalties)).sum(axis=0) / self.T

    def spectrum(self, counts):
        N = 1 / np.mean(1 / counts)
        j = np.arange(6, min(30, len(self.mu)) + 1)
        slope, log_a = np.polyfit(np.log(j), np.log(N * self.mu[j-1]), 1)
        b = -slope
        rate = np.exp(-(np.log(N) + b * np.log(self.T)) / (b + 1))
        return b, log_a, rate

    def plugin(self, cv, spectrum):
        """Theorem 8, using the pilot residuals and m = 10 directions."""
        b, log_a, rate = spectrum
        pilot = max(cv, 1e-20)
        residual = self.u * pilot / (self.mu + pilot)
        sigma2 = (self.null + residual @ residual) / self.T
        A = np.sum((self.u[:10]**2 - sigma2) / self.mu[:10]) / (4 * self.T)
        if b <= 1 or sigma2 <= 0 or A <= 0:
            return cv
        # pi*(b-1)/sin(pi/b), evaluated near b = 1 without cancellation.
        ratio = b / np.sinc((b - 1) / b)
        log_c = b / (b + 1) * (np.log(sigma2 * ratio / A) + log_a / b - 3 * np.log(b))
        return np.exp(log_c) * rate


def fit_year(grams, t, window=None):
    """At each annual refit, each cross block covers at most 12 subsequent months."""
    start = t - window if window else 0
    return [(Ridge(G[start:t, start:t]), G[t:t+12, start:t]) for G in grams]


def cv_path(grams):
    """Expand training annually. Validate on the last five completed test years."""
    history = []
    for t in range(60, grams.shape[1], 12):
        models = fit_year(grams, t)
        if t >= 120:
            band, i = choose(np.vstack(history[-5:]))
            model, cross = models[band]
            yield t, band, PENALTIES[i], model, cross
        history.append(np.stack([m.payoffs(x, PENALTIES) for m, x in models], axis=1))


def cv_returns(grams):
    """Selected monthly payoffs, including the final partial year."""
    return np.concatenate([m.payoffs(x, lam)[:, 0] for _, _, lam, m, x in cv_path(grams)])


def paired_payoffs(model, cross, cv, counts):
    """Table V. Hold the CV-selected length scale fixed across the two penalties."""
    plugin = model.plugin(cv, model.spectrum(counts[:model.T]))
    return model.payoffs(cross, [cv, plugin])


def comparison(grams, counts, window):
    """Table I. Each scale has its own CV pilot and plug-in validation history."""
    grid, initial, plugin = [], [], []
    returns = []
    for t in range(60, len(counts), 12):
        models = fit_year(grams, t, window)
        sample = counts[t-window:t] if window else counts[:t]
        spectra = [m.spectrum(sample) for m, _ in models]
        paths = np.stack([m.payoffs(x, PENALTIES) for m, x in models], axis=1)
        if t < 120:
            # At the first refit jointly select c_0 and the length scale.
            if window is None:
                initial.append(np.stack([m.payoffs(x, s[2] * PENALTIES[1:])
                                         for (m, x), s in zip(models, spectra)], axis=1))
            grid.append(paths)
            continue

        valid = np.vstack(grid[-5:])
        band, i = choose(valid)
        plug = []
        for j, (m, x) in enumerate(models):
            _, k = choose(valid[:, j:j+1])
            penalty = m.plugin(PENALTIES[k], spectra[j])
            plug.append(m.payoffs(x, penalty))
        plug = np.column_stack(plug)

        if window is None:
            if t == 120:
                _, k = choose(np.vstack(initial))
                c0 = PENALTIES[k+1]
                initial = [v[:, :, k] for v in initial]
            b0, _ = choose(np.vstack(initial[-5:])[:, :, None])
            init = np.column_stack([m.payoffs(x, c0 * s[2])
                                    for (m, x), s in zip(models, spectra)])

        # February 1978 is the first month with five years of plug-in payoffs.
        if t >= 180:
            bp, _ = choose(np.vstack(plugin[-5:])[:, :, None])
            result = [paths[:, band, i], plug[:, bp]]
            if window is None:
                result.append(init[:, b0])
            returns.append(np.column_stack(result))
        grid.append(paths)
        plugin.append(plug)
        if window is None:
            initial.append(init)
    return np.vstack(returns)
