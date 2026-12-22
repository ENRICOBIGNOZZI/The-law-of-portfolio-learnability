"""Section VI. One-factor market and managed returns for N = 30."""

from functools import cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import qr
from scipy.signal import lfilter
from scipy.special import ndtr
from scipy.stats import multivariate_t, qmc

N = 30
RHO = 0.5
SIGMA_F = 0.00075
SIGMA_EPS = 0.045
SEED = 171042


@cache
def psi():
    """Tabulate the 1,000-term periodic series once for all trials."""
    z = np.linspace(0, 1, 65537)
    values = np.zeros_like(z)
    for m in range(1, 1001):
        values += np.cos(2 * np.pi * m * z) / (m**3.5 * np.log1p(m))
    return CubicSpline(z, values, bc_type="periodic")


def market(Z):
    """Return the loadings B_t and conditional factor premium lambda_t."""
    beta = 1 + .6 * (psi()(Z) @ np.array([-1., -.01, -.01]))
    q = np.sum(beta**2, axis=1)
    v = SIGMA_EPS**2 + SIGMA_F**2 * q
    # The smaller root gives the population rule W*(z) = N beta(z).
    premium = 2 * v / (1 + np.sqrt(1 - 4 * q * v))
    return beta, premium


def idiosyncratic_shock(rng, shape):
    """Truncate at 100 standard deviations. The variance rounds to one."""
    x = rng.standard_normal(shape)
    while np.any(np.abs(x) > 100):
        outside = np.abs(x) > 100
        x[outside] = rng.standard_normal(outside.sum())
    return x


def sample(T, trial):
    """Row t pairs Z_t with R_{t+1}. Each AR(1) starts in its stationary distribution."""
    rng = np.random.default_rng([SEED + T, N, trial])
    innovations = rng.standard_normal((T, N, 3))
    innovations[1:] *= np.sqrt(1 - RHO**2)
    Z = ndtr(lfilter([1.], [1., -RHO], innovations, axis=0))
    beta, premium = market(Z)
    factor = premium + SIGMA_F * rng.standard_normal(T)
    R = beta * factor[:, None] + SIGMA_EPS * idiosyncratic_shock(rng, beta.shape)
    return Z, R


def frequencies():
    """Matérn 3/2, length scale 0.6. Each draw gives a cosine and a sine."""
    rng = np.random.default_rng(SEED)
    return multivariate_t.rvs(shape=np.eye(3), df=3, size=5000, random_state=rng) / .6


def features(Z, omega):
    angles = Z @ omega.T
    return np.concatenate([np.cos(angles), np.sin(angles)], axis=-1) / np.sqrt(len(omega))


def basis(omega):
    """Orthogonal coordinates fixed before training, independent of all trial draws."""
    points = qmc.Sobol(3, seed=130).random_base2(11)
    Q, _ = qr(features(points, omega).T, mode="economic", overwrite_a=True)
    return Q[:, :1536].copy()


def managed(Z, R, omega):
    """Row t averages phi(Z_it) times R_i,t+1 over all N stocks."""
    X = np.empty((len(Z), 2 * len(omega)))
    for i in range(0, len(Z), 16):
        block = slice(i, i + 16)
        X[block] = np.einsum("tn,tnp->tp", R[block], features(Z[block], omega)) / N
    return X


def population(omega, Q):
    """Integrate conditional moments over 4,096 Sobol states independent of training."""
    Z = qmc.Sobol(3 * N, seed=8123).random_base2(12).reshape(-1, N, 3)
    beta, premium = market(Z)
    p = np.mean(premium * np.sum(beta**2, axis=1))
    mean = np.zeros(Q.shape[1])
    second = np.zeros((len(mean), len(mean)))
    for i in range(0, len(Z), 16):
        block = slice(i, i + 16)
        # Project the whole block at once, then recover the state and stock indices.
        stock = features(Z[block].reshape(-1, 3), omega) @ Q / N
        phi = stock.reshape(-1, N, len(mean))
        common = np.einsum("tn,tnp->tp", beta[block], phi)
        mean += premium[block] @ common
        common *= np.sqrt(premium[block, None]**2 + SIGMA_F**2)
        second += common.T @ common + SIGMA_EPS**2 * (stock.T @ stock)
    return mean / len(Z), second / len(Z), p
