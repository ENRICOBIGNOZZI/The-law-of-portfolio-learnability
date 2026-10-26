"""Calcolo compilato delle stesse serie e feature Fourier della simulazione."""

from functools import lru_cache

import numpy as np
from numba import njit, prange
from scipy.linalg import eigh


@lru_cache(maxsize=8)
def loading_table(M, s):
    """Tutte le M armoniche, con errore di interpolazione <= 1e-16.

    L'errore Hermite cubico e' limitato da sup|f^(4)|/(384*L**4).
    FFT e operazioni float aggiungono l'arrotondamento in doppia precisione.
    """
    if not isinstance(M, (int, np.integer)) or M <= 0:
        raise ValueError("M deve essere un intero positivo.")
    if not np.isfinite(s):
        raise ValueError("s deve essere finito.")
    m = np.arange(1, M+1, dtype=float)
    coefficients = 1/(m**(s+0.5)*np.log(m+1))
    fourth_bound = (2*np.pi)**4*np.sum(m**4*np.abs(coefficients))
    minimum = max(2*M+2, (fourth_bound/(384e-16))**0.25)
    size = 1 << int(np.ceil(np.log2(minimum)))
    spectrum = np.zeros(size//2+1, dtype=complex)
    spectrum[1:M+1] = size*coefficients/2
    values = np.fft.irfft(spectrum, n=size)
    derivative = np.fft.irfft(spectrum*(2j*np.pi*np.arange(len(spectrum))), n=size)
    differences = np.roll(values, -1)-values
    first = derivative/size
    following = np.roll(first, -1)
    table = np.column_stack((values, first,
                             3*differences-2*first-following,
                             -2*differences+first+following))
    table.setflags(write=False)
    return table, fourth_bound/(384*size**4)


@njit(cache=True, parallel=True)
def _evaluate_loading_table(z, table):
    flat = z.ravel()
    out = np.empty(flat.size)
    size = len(table)
    for i in prange(flat.size):
        if not np.isfinite(flat[i]):
            out[i] = np.nan
            continue
        position = (flat[i]-np.floor(flat[i]))*size
        index = int(position)
        fraction = position-index
        if index == size:
            index = 0
        out[i] = ((table[index, 3]*fraction+table[index, 2])*fraction
                  +table[index, 1])*fraction+table[index, 0]
    return out.reshape(z.shape)


def fourier_series(z, M, s=3):
    """Serie finita periodica, valutata alla precisione numerica float64."""
    table, _ = loading_table(M, s)
    return _evaluate_loading_table(np.asarray(z, dtype=float), table)

@njit(cache=True, parallel=True, fastmath={"reassoc", "contract"})
def periodic_managed_returns(Z, R, frequencies, scales):
    """Feature Fourier tridimensionali, con armoniche condivise e somme SIMD."""
    T, N, D = Z.shape
    if D != 3:
        raise ValueError("La simulazione periodica usa D=3.")
    radius = int(np.max(np.abs(frequencies))) if len(frequencies) else 0
    pairs = len(frequencies)
    G = np.empty((T, 1+2*pairs))
    for t in prange(T):
        cosine = np.empty((3, 2*radius+1, N))
        sine = np.empty((3, 2*radius+1, N))
        for d in range(3):
            for i in range(N):
                c = np.cos(2*np.pi*Z[t, i, d])
                s = np.sin(2*np.pi*Z[t, i, d])
                real, imaginary = 1.0, 0.0
                cosine[d, radius, i], sine[d, radius, i] = 1.0, 0.0
                for k in range(1, radius+1):
                    real, imaginary = real*c-imaginary*s, real*s+imaginary*c
                    cosine[d, radius+k, i] = real
                    cosine[d, radius-k, i] = real
                    sine[d, radius+k, i] = imaginary
                    sine[d, radius-k, i] = -imaginary
        total = 0.0
        for i in range(N):
            total += R[t, i]
        G[t, 0] = total/N
        for m in range(pairs):
            k0, k1, k2 = frequencies[m, 0]+radius, frequencies[m, 1]+radius, frequencies[m, 2]+radius
            real_sum, imaginary_sum = 0.0, 0.0
            for i in range(N):
                real = cosine[0,k0,i]*cosine[1,k1,i]-sine[0,k0,i]*sine[1,k1,i]
                imaginary = cosine[0,k0,i]*sine[1,k1,i]+sine[0,k0,i]*cosine[1,k1,i]
                real_sum += R[t,i]*(real*cosine[2,k2,i]-imaginary*sine[2,k2,i])
                imaginary_sum += R[t,i]*(real*sine[2,k2,i]+imaginary*cosine[2,k2,i])
            G[t,1+m] = real_sum*scales[m]/N
            G[t,1+pairs+m] = imaginary_sum*scales[m]/N
    return G

def fit_ridge(G, lam):
    """Ridge e complexity dallo spettro simmetrico della matrice piu' piccola."""
    G = np.asarray(G, dtype=float)
    if G.ndim != 2 or min(G.shape) == 0 or not np.isfinite(G).all():
        raise ValueError("G deve essere una matrice finita non vuota.")
    if not np.isfinite(lam) or lam <= 0:
        raise ValueError("La simulazione richiede una regolarizzazione positiva.")
    T, P = G.shape
    dual = T <= P
    gram = G @ G.T if dual else G.T @ G
    values, vectors = eigh(gram, check_finite=False, driver="evr")
    values = np.maximum(values, 0.0)
    denominator = values+T*lam
    target = np.ones(T) if dual else G.sum(axis=0)
    solution = vectors @ ((vectors.T @ target)/denominator)
    theta = G.T @ solution if dual else solution
    complexity = float(np.sum(values/denominator))
    return theta, complexity


@njit(cache=True, parallel=True, fastmath={"reassoc", "contract"})
def conditional_policy_moments(Z, B, frequencies, scales, coefficients, sigma_eps):
    """Integra esattamente gli shock Rad, per tutte le policy e gli stati Z.

    Restituisce E_t[R_hat-R_star] ed E_t[(R_hat-R_star)^2].
    Gli stati delle caratteristiche sono integrati separatamente via QMC.
    """
    T, N, D = Z.shape
    P = coefficients.shape[1]
    pairs = len(frequencies)
    radius = int(np.max(np.abs(frequencies))) if pairs else 0
    mean_error = np.empty((T, P))
    risk = np.empty((T, P))
    for t in prange(T):
        cosine = np.empty((3, 2*radius+1, N))
        sine = np.empty((3, 2*radius+1, N))
        for d in range(3):
            for i in range(N):
                c, s = np.cos(2*np.pi*Z[t,i,d]), np.sin(2*np.pi*Z[t,i,d])
                real, imaginary = 1., 0.
                cosine[d,radius,i], sine[d,radius,i] = 1., 0.
                for k in range(1, radius+1):
                    real, imaginary = real*c-imaginary*s, real*s+imaginary*c
                    cosine[d,radius+k,i] = cosine[d,radius-k,i] = real
                    sine[d,radius+k,i], sine[d,radius-k,i] = imaginary, -imaginary
        weights = np.empty((N, P))
        for i in range(N):
            for p in range(P):
                weights[i,p] = coefficients[0,p]
        for m in range(pairs):
            k0, k1, k2 = frequencies[m,0]+radius, frequencies[m,1]+radius, frequencies[m,2]+radius
            for i in range(N):
                real = cosine[0,k0,i]*cosine[1,k1,i]-sine[0,k0,i]*sine[1,k1,i]
                imaginary = cosine[0,k0,i]*sine[1,k1,i]+sine[0,k0,i]*cosine[1,k1,i]
                u = scales[m]*(real*cosine[2,k2,i]-imaginary*sine[2,k2,i])
                v = scales[m]*(real*sine[2,k2,i]+imaginary*cosine[2,k2,i])
                for p in range(P):
                    weights[i,p] += u*coefficients[1+m,p]+v*coefficients[1+pairs+m,p]
        squared_beta = np.sum(B[t]**2)
        premium = N/(2*squared_beta)
        factor_second = N*N/(2*squared_beta*squared_beta)-sigma_eps**2/squared_beta
        for p in range(P):
            exposure, idiosyncratic = 0., 0.
            for i in range(N):
                difference = (weights[i,p]-B[t,i])/N
                exposure += difference*B[t,i]
                idiosyncratic += difference*difference
            mean_error[t,p] = premium*exposure
            risk[t,p] = factor_second*exposure*exposure+sigma_eps**2*idiosyncratic
    return mean_error, risk
