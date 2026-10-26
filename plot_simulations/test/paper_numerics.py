"""Ridge e complexity esatte, con Cholesky invece di tutti gli autovettori."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpotri


def ridge_from_moments(second, mean, penalty):
    """C = P - lambda Tr[(second + lambda I)^-1], senza stima stocastica."""
    matrix = np.array(second, dtype=float, order='F', copy=True)
    p = len(matrix)
    diagonal=np.broadcast_to(np.asarray(penalty,dtype=float),(p,))
    if np.any(diagonal<=0):
        raise ValueError('Penalty diagonale non positiva.')
    matrix.flat[::p+1] += diagonal
    factor, lower = cho_factor(matrix, lower=True, overwrite_a=True, check_finite=False)
    theta = cho_solve((factor,lower),mean,check_finite=False)
    inverse, info = dpotri(factor,lower=int(lower),overwrite_c=True)
    if info != 0:
        raise RuntimeError(f'Inversione Cholesky fallita: info={info}')
    complexity = p-np.dot(diagonal,np.diag(inverse))
    return theta,float(complexity)


def verify():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
    from simulation_numerics import fit_ridge
    rng=np.random.default_rng(9142)
    for n,p in [(40,65),(150,65),(1100,999)]:
        G=rng.normal(size=(n,p))*np.geomspace(1,.0001,p)
        for penalty in [.1,.001,1e-6]:
            theta,c=ridge_from_moments(G.T@G/n,G.mean(axis=0),penalty)
            ref,cref=fit_ridge(G,penalty)
            np.testing.assert_allclose(theta,ref,rtol=2e-6,atol=2e-9)
            np.testing.assert_allclose(c,cref,rtol=2e-9,atol=2e-9)
        ratio=np.r_[1.,np.geomspace(.002,.02,p-1)]
        penalty=3e-8
        theta,c=ridge_from_moments(G.T@G/n,G.mean(axis=0),penalty/ratio**2)
        ref,cref=fit_ridge(G*ratio,penalty)
        np.testing.assert_allclose(theta,ref*ratio,rtol=2e-5,atol=2e-7)
        np.testing.assert_allclose(c,cref,rtol=2e-6,atol=2e-6)
    print('PASS: Cholesky vs solver di produzione; caso duale, primale e 999 feature.')


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=4):
        verify()
