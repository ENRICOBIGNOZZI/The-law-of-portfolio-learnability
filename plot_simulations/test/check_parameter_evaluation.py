"""Quadrature and finite-feature diagnostics for the sensitivity experiment."""
import json
import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from check_parameter_regimes import (OUT,CASES,FEATURES,benchmark,loadings,loading_constants,
                                    moments,evaluate,fourier_series)


def main():
    rows=[];floors=[]
    for case in CASES:
        for power,seed in [(15,83092),(17,93092)]:
            _,B=benchmark(case,power=power,seed=seed)
            premium,factor2,eps2,scale=moments(B,case)
            exposure=B.mean(1)
            mean=np.mean(premium*exposure)
            second=np.mean((premium**2+factor2)*exposure**2+eps2/case['N'])
            rows.append(dict(case=case['name'],states=2**power,seed=seed,
                             SR_constant=np.sqrt(12)*mean/np.sqrt(second-mean**2),
                             SR_star=np.sqrt(12/case['gamma']),sigma_eps_squared=eps2,
                             factor_variance_mean=factor2.mean(),
                             beta_lower=loading_constants(case['kind'],case['strength'])[2],
                             beta_upper=loading_constants(case['kind'],case['strength'])[1]))
        coeff=np.zeros(999);coeff[0]=1
        freq=FEATURES.frequencies
        if case['kind']=='additive':
            for j,k in enumerate(freq):
                if np.count_nonzero(k)==1:
                    m=np.abs(k).sum()
                    coeff[j+1]=case['strength']/(m**3.5*np.log(m+1))/FEATURES.scales[j]
        else:
            h=fourier_series(np.arange(65536)/65536,1000,3)
            scale=loading_constants(case['kind'],case['strength'])[3]
            oned=np.exp(scale*h);oned/=oned.mean()
            fourier=np.fft.rfft(oned).real/len(oned)
            coeff[1:1+len(freq)]=2*np.prod(fourier[np.abs(freq)],axis=1)/FEATURES.scales
        coeff*=2/(1+case['gamma'])
        val=evaluate(coeff[:,None],benchmark(case,power=15,seed=83092),case)
        floors.append(dict(case=case['name'],truncated_oracle_loss=float(val['loss'][0]),
                          truncated_oracle_SR_gap=float(val['SR_gap'][0]),
                          interpretation='upper bound on best-in-span loss, not exact approximation floor'))
    pd.DataFrame(rows).to_csv(OUT/'constant_policy_refinement.csv',index=False)
    pd.DataFrame(floors).to_csv(OUT/'feature_approximation.csv',index=False)
    print(pd.DataFrame(rows).query('states==131072').to_string(index=False),flush=True)
    print(pd.DataFrame(floors).to_string(index=False),flush=True)

if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):main()
