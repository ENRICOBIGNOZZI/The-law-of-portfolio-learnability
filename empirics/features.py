"""Section VII. Stock features and managed returns, with common draws across dates."""

import numpy as np
from scipy.linalg import eigh

from panel import month


def whiten(Z):
    """Return Sigma^{-1/2}(Z - mean Z) on the retained eigenspace."""
    centered = Z.astype(float) - Z.mean(axis=0, dtype=float)
    values, vectors = eigh(centered.T @ centered / len(Z))
    keep = values > 1e-8 * values[-1]
    basis = vectors[:, keep]
    return ((centered @ basis) / np.sqrt(values[keep])) @ basis.T


def calibrate(panel):
    """Use only the first 60 formation months (Appendix E.1)."""
    variances = []
    for t in range(60):
        Z, _, _ = month(panel, t)
        variances.append([Z.var(0, dtype=float).sum(), whiten(Z).var(0).sum()])
    v, w = np.mean(variances, axis=0)
    gamma = 2 * np.sqrt(v / w)
    return np.sqrt(2 * v), gamma, np.sqrt(2 * (v + gamma**2 * w))


def initial_draws(matern):
    """First 3,000 frequencies. The Matérn 3/2 spectrum is Student t with 3 df."""
    blocks, phases, radii = [], [], []
    for seed in (42, 43, 44):
        rng = np.random.default_rng(seed)
        omega = rng.normal(size=(135, 1000))
        radius = np.sqrt(rng.chisquare(3, 1000) / 3) if matern else np.ones(1000)
        blocks.append(omega / radius)
        phases.append(rng.uniform(0, 2*np.pi, 1000))
        radii.append(radius)
    return np.column_stack(blocks), np.concatenate(phases), np.concatenate(radii)


def matern_draws():
    """Each frequency shares its radial draw across the rank and whitened blocks."""
    first, phase, radius = initial_draws(True)
    extra = np.random.default_rng(817021).normal(size=first.shape) / radius
    ranks, white, phases = [first], [extra], [phase]
    for block in range(1, 8):
        rng = np.random.default_rng(817100 + block)
        radius = np.sqrt(rng.chisquare(3, 3000) / 3)
        ranks.append(rng.normal(size=first.shape) / radius)
        white.append(rng.normal(size=first.shape) / radius)
        # Reproduce the position of the phase in the original random stream.
        rng.normal(size=(4, *first.shape))
        phases.append(rng.uniform(0, 2*np.pi, 3000))
    return np.column_stack(ranks), np.column_stack(white[:4]), np.concatenate(phases)


def gaussian_and_relu_draws():
    """Preserve the common random numbers across Tables II, III and V."""
    first, phase, _ = initial_draws(False)
    base = np.random.default_rng(171042)
    hidden = base.normal(size=(3000, 135)).T
    base.uniform(size=3000)
    tangent = base.choice([-1., 1.], size=hidden.shape)

    rng = np.random.default_rng(775222)
    gaussian = np.column_stack([first, rng.normal(size=(135, 21000))])
    phases = np.r_[phase, rng.uniform(0, 2*np.pi, 21000)]
    hidden = np.column_stack([hidden, rng.normal(size=(135, 9000))])
    tangent = np.column_stack([tangent, rng.choice([-1., 1.], size=(135, 9000))])
    relu = np.column_stack([hidden[:, :6000], tangent[:, :6000]])

    # Additional coordinates for the joint 270-characteristic map.
    g, h = np.split(rng.normal(size=(270, 6000)), 2, axis=1)
    v = rng.choice([-1., 1.], size=(270, 3000))
    rng = np.random.default_rng(775223)
    white_g = np.column_stack([g, rng.normal(size=(270, 9000))])
    white_relu = np.column_stack([h, rng.normal(size=h.shape), v, rng.choice([-1., 1.], size=v.shape)])
    return (gaussian, white_g[:135], phases), (relu, white_relu[:135], None)


def draws(name, enriched=False):
    """The first P columns give a nested P-feature map."""
    if name == "matern":
        omega, white, phase = matern_draws()
    else:
        gaussian, relu = gaussian_and_relu_draws()
        omega, white, phase = gaussian if name == "gaussian" else relu
    if enriched:
        omega = np.vstack([omega[:, :12000], white])
    if phase is not None:
        phase = phase[:omega.shape[1]].astype("f")
    return omega.astype("f"), phase


def fourier_errors(panel, ell, name):
    """Monthly mean squared kernel errors on 32 disjoint pairs, Figure 13."""
    rng = np.random.default_rng(812227)
    omega, phase = draws(name)
    mse = []
    for t in range(120, 719):
        Z, _, _ = month(panel, t)
        x = Z[rng.choice(len(Z), 64, replace=False)].astype(float) / ell
        r = np.linalg.norm(x[::2] - x[1::2], axis=1)
        if name == "gaussian":
            exact = np.exp(-r**2 / 2)
        else:
            exact = (1 + np.sqrt(3)*r) * np.exp(-np.sqrt(3)*r)
        phi = np.cos(x @ omega + phase)
        products = 2 * phi[::2] * phi[1::2]
        approx = products.reshape(32, 24, 1000).sum(axis=2).cumsum(axis=1)
        approx /= np.arange(1000, 24001, 1000)
        mse.append(((approx - exact[:, None])**2).mean(axis=0))
    return np.array(mse)


def polynomial(Z, R):
    """X_{N,t} for (1 + x'y)^2. Store one copy of each interaction."""
    Z = Z.astype(float)
    r = R / len(R)
    i, j = np.triu_indices(Z.shape[1])
    second = Z.T @ (r[:, None] * Z)
    return np.r_[r.sum(), np.sqrt(2) * (r @ Z),
                 second[i, j] * np.where(i == j, 1, np.sqrt(2))]


def polynomial_scores(Z, beta):
    """Evaluate the same quadratic policy without a stock-by-monomial array."""
    d = Z.shape[1]
    i, j = np.triu_indices(d)
    matrix = np.zeros((d, d))
    matrix[i, j] = beta[d+1:] * np.where(i == j, 1, np.sqrt(2))
    Z = Z.astype(float)
    return beta[0] + np.sqrt(2) * (Z @ beta[1:d+1]) + ((Z @ matrix) * Z).sum(axis=1)


def feature_blocks(Z, omega, phase, scales):
    """Bound memory by projecting 256 stocks at a time."""
    for i in range(0, len(Z), 256):
        block = slice(i, i + 256)
        angles = Z[block] @ omega
        if phase is None:
            # Finite ReLU NTK in Table V, half level and half derivative features.
            h, v = np.split(angles, 2, axis=1)
            phi = np.column_stack([h.clip(min=0), v * (h > 0)])
            yield block, 0, phi
        else:
            for j, ell in enumerate(scales):
                yield block, j, np.cos(angles / float(ell) + phase)


def managed(panel, name, scales, P, gamma=None):
    """X[t] = sum_i R[i,t+1] phi(Z[i,t]) / N_t, one matrix per scale."""
    joint = gamma is not None
    if name in ("linear", "quadratic"):
        rows = []
    else:
        omega, phase = draws(name, joint)
        omega = omega[:, :P].copy()
        if phase is not None:
            phase = phase[:P]
        X = np.zeros((len(scales), 719, P))

    for t in range(719):
        Z, R, _ = month(panel, t)
        if joint:
            Z = np.column_stack([Z, gamma * whiten(Z)]).astype("f")
        if name == "linear":
            rows.append((R / len(R)) @ Z.astype(float))
        elif name == "quadratic":
            rows.append(polynomial(Z, R))
        else:
            r = (R / len(R)).astype("f")
            for block, j, phi in feature_blocks(Z, omega, phase, scales):
                X[j, t] += r[block] @ phi
    if name in ("linear", "quadratic"):
        return np.array(rows)[None]
    # Normalize after selecting the first P columns for each feature budget.
    return X
