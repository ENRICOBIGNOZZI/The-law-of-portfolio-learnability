"""Valutazione indipendente: shock integrati, caratteristiche via Sobol scrambled.

Il training resta fissato. Lo Sharpe qui e' una quadratura del rapporto di
momenti della legge stazionaria, non lo Sharpe di una serie finita di rendimenti.
"""

from functools import lru_cache

import numpy as np
from scipy.linalg import eigvalsh
from scipy.stats import qmc

from kernels import periodic_sobolev_features
from simulation_numerics import (
    conditional_policy_moments, fourier_series, periodic_managed_returns,
)


@lru_cache(maxsize=3)
def population_benchmark(N, delta, a, M, s, M_features, ell, power=10, scramble_seed=73091):
    """Stessa quadratura indipendente per tutte le policy, senza usare il test."""
    Z = qmc.Sobol(d=3*N, scramble=True, seed=scramble_seed).random_base2(power).reshape(-1,N,3)
    B = 1+delta*np.sum(np.asarray(a)*fourier_series(Z,M,s),axis=-1)
    squared = np.sum(B*B,axis=1)
    # sigma_eps=1 nella specifica del paper.
    factor_second = N*N/(2*squared*squared)-1/squared
    features = periodic_sobolev_features(3,M=M_features,s=s,ell=ell)
    exposures = periodic_managed_returns(Z,B,features.frequencies,features.scales)
    weighted = exposures*np.sqrt(factor_second[:,None])
    second = weighted.T@weighted/len(Z)
    diagonal = np.r_[1.,features.scales**2/2,features.scales**2/2]/N
    second.flat[::len(second)+1] += diagonal
    spectrum = np.maximum(eigvalsh(second,check_finite=False),0.)
    return Z,B,features.frequencies,features.scales,spectrum


def evaluate_population(coefficients, benchmark, sigma_eps=1.):
    Z,B,frequencies,scales,_ = benchmark
    coefficients = np.asarray(coefficients,dtype=float)
    if (coefficients.ndim != 2 or coefficients.shape[0] != 1+2*len(frequencies)
            or not np.isfinite(coefficients).all()):
        raise ValueError("Coefficienti incompatibili con le feature della quadratura.")
    shift,risk = conditional_policy_moments(Z,B,frequencies,scales,coefficients,sigma_eps)
    h = shift.mean(axis=0)
    regret = risk.mean(axis=0)
    mean = .5+h
    variance = .25+h+regret-h*h
    if np.any(variance <= 0):
        raise ValueError("Varianza di popolazione non positiva.")
    sharpe = np.sqrt(12)*mean/np.sqrt(variance)
    # E4 assicura SR <= SR_star anche per la quadratura finita degli stati Z.
    if np.any(sharpe > np.sqrt(12)+1e-10):
        raise RuntimeError("La quadratura viola il benchmark di Sharpe.")
    return dict(Q_hat=.5+regret,regret=regret,SR_hat=sharpe,
                SR_gap=np.sqrt(12)-sharpe,population_eval_points=len(Z))
