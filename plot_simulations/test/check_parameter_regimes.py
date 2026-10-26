"""Isolated DGP sensitivity: stronger loadings, total noise, and persistence.

The exponential loading is a DECLARED alternative to the paper's additive
loading. It is positive, bounded and periodic. With finite Fourier truncation
it is smooth; the original H^3 regularity is also preserved by composition.
No rate equality or earlier asymptotic onset is imposed by parameter selection.
"""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.stats import qmc
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from experiment_common import ROOT, sim, FEATURES
from simulation_numerics import fourier_series, periodic_managed_returns, conditional_policy_moments
from calibrate_kernel import scaling

OUT = ROOT/'results_simulations/test_parameter_regimes'
TIMES = [20,50,100,200,450,1000,2200,5000,10000]
CS = [.01,.1,1.,10.,100.]
PILOTS = [51042,51043,51044]
CASES = [dict(name='additive_N2',N=2,kind='additive',strength=.21,gamma=1.),
         dict(name='heterogeneous_N2',N=2,kind='exponential',strength=1.3,gamma=1.),
         dict(name='heterogeneous_N5',N=5,kind='exponential',strength=1.3,gamma=1.),
         dict(name='strong_N5',N=5,kind='exponential',strength=1.7,gamma=1.),
         dict(name='low_noise_N5',N=5,kind='exponential',strength=1.3,gamma=.5),
         dict(name='high_noise_N5',N=5,kind='exponential',strength=1.3,gamma=2.)]

@lru_cache(None)
def loading_constants(kind,strength):
    m=np.arange(1,1001,dtype=float)
    coefficients=1/(m**3.5*np.log(m+1))
    bound=coefficients.sum(); variance=np.sum(coefficients**2)/2
    if kind=='additive':
        return 1.,1+3*strength*bound,1-3*strength*bound,1.
    scale=strength/np.sqrt(3*variance)
    h=fourier_series((np.arange(65536)+.5)/65536,1000,3)
    normal=np.exp(scale*h).mean()**3
    return normal,np.exp(3*scale*bound)/normal,np.exp(-3*scale*bound)/normal,scale


def loadings(Z,case):
    h=fourier_series(Z,1000,3).sum(axis=-1)
    norm,upper,lower,scale=loading_constants(case['kind'],case['strength'])
    assert lower>0
    B=1+case['strength']*h if case['kind']=='additive' else np.exp(scale*h)/norm
    assert np.all((B>=lower)&(B<=upper))
    return B


def moments(B,case):
    N=case['N']; gamma=case['gamma']
    _,upper,_,_=loading_constants(case['kind'],case['strength'])
    # A global bound makes the base factor variance strictly positive for ALL Z.
    eps2=.5*N/(4*upper**2)
    S=np.sum(B**2,axis=1)
    premium=N/(2*S)
    factor2=N*N/(4*S*S)-eps2/S
    assert np.all(factor2>0)
    oracle_scale=2/(1+gamma)
    eigenvalue=(premium**2+gamma*factor2)*S+gamma*eps2
    np.testing.assert_allclose(eigenvalue*oracle_scale/N,premium,rtol=3e-14)
    return premium,gamma*factor2,gamma*eps2,oracle_scale


def benchmark(case,power=11,seed=63091):
    Z=qmc.Sobol(3*case['N'],scramble=True,seed=seed).random_base2(power).reshape(-1,case['N'],3)
    B=loadings(Z,case)
    return Z,B


def evaluate(theta,bench,case):
    Z,B=bench
    _,_,eps2,oracle_scale=moments(B,case)
    # Actual second moment is a=(1+gamma)/2 times a discriminant-zero
    # second moment with idiosyncratic variance eps2/a.
    a=1/oracle_scale
    shift,risk=conditional_policy_moments(Z,B,FEATURES.frequencies,FEATURES.scales,
                                        theta/oracle_scale,np.sqrt(eps2/a))
    h=shift.mean(0); risk=risk.mean(0)
    mean=oracle_scale*(.5+h)
    second=oracle_scale*(.5+2*h+risk)
    sr=np.sqrt(12)*mean/np.sqrt(second-mean**2)
    star=np.sqrt(12/case['gamma'])
    assert np.all(np.isfinite(sr)) and np.all(sr<=star+1e-9)
    return dict(loss=oracle_scale*risk,SR=sr,SR_gap=star-sr,SR_star=star)


def history(case,rho,seed):
    rng=np.random.default_rng(seed)
    Z=sim.Z_process(10000,case['N'],3,rho,rng)
    B=loadings(Z,case)
    premium,factor2,eps2,oracle_scale=moments(B,case)
    eta=rng.choice([-1,1],size=len(Z))
    xi=rng.choice([-1,1],size=B.shape)
    R=B*(premium+np.sqrt(factor2)*eta)[:,None]+np.sqrt(eps2)*xi
    G=periodic_managed_returns(Z,R,FEATURES.frequencies,FEATURES.scales)
    payoff=oracle_scale*np.sum(B*R,axis=1)/case['N']
    # Conditional normal equation: the oracle score is a martingale difference.
    score=G[:,[0,1,2,3]]*(1-payoff[:,None])
    diagnostics=[]
    for label,x in [('loading',B[:,0]),('oracle_score',score[:,0])]:
        for lag in [1,5,20]:
            diagnostics.append(dict(series=label,lag=lag,acf=np.corrcoef(x[:-lag],x[lag:])[0,1]))
    diagnostics.append(dict(series='factor_variance_mean',lag=0,acf=float(factor2.mean())))
    return G,diagnostics


def fit_candidates(G,cs):
    ratio=scaling(8.)
    policies=[];labels=[]
    for n in TIMES:
        H=G[:n]*ratio
        dual=n<len(ratio)
        gram=H@H.T if dual else H.T@H
        values,vectors=eigh(gram,check_finite=False)
        values=np.maximum(values,0)
        target=np.ones(n) if dual else H.sum(0)
        penalties=np.asarray(cs)*8.**(-6)*n**(-2/3)
        solution=vectors@((vectors.T@target)[:,None]/(values[:,None]+n*penalties))
        theta=(H.T@solution if dual else solution)*ratio[:,None]
        policies.extend(theta.T)
        complexity=(values[:,None]/(values[:,None]+n*penalties)).sum(0)
        labels.extend((n,float(c),float(pen),float(comp)) for c,pen,comp in zip(cs,penalties,complexity))
    return np.column_stack(policies),labels


def main():
    OUT.mkdir(exist_ok=True)
    config=dict(status='running',cases=CASES,T=TIMES,pilot_seeds=PILOTS,c_grid=CS,
                selection='minimum mean T^(2/3)*validation loss; never slope or initial SR',
                noise='gamma multiplies BOTH innovation variances, including factor variance; means fixed',
                oracle='Wstar=2 beta/(1+gamma), SRstar=sqrt(12/gamma)',
                alternative_loading='exp(tau sum h3 / sqrt(3 Var(h3))) / normalizer',
                rho_pilot=.5,ell=8,b=2,production_code_modified=False)
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    path=OUT/'pilot_trials.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={(r['case'],int(r['seed'])) for r in rows}
    constants=[]
    for case in CASES:
        bench=benchmark(case)
        theta=np.zeros((999,1));theta[0]=1
        val=evaluate(theta,bench,case)
        _,f2,e2,scale=moments(bench[1],case)
        constants.append(dict(case=case['name'],N=case['N'],sigma_eps_squared=e2,
                              factor_variance_mean=f2.mean(),SR_constant=val['SR'][0],
                              SR_star=val['SR_star'],beta_lower=loading_constants(case['kind'],case['strength'])[2],
                              beta_upper=loading_constants(case['kind'],case['strength'])[1]))
        for seed in PILOTS:
            if (case['name'],seed) in done: continue
            G,_=history(case,.5,seed)
            theta,labels=fit_candidates(G,CS)
            values=evaluate(theta,bench,case)
            for j,(n,c,pen,comp) in enumerate(labels):
                rows.append(dict(case=case['name'],seed=seed,T_train=n,c=c,lambda_reg=pen,
                                 complexity=comp,**{k:float(v[j]) if np.ndim(v) else float(v) for k,v in values.items()}))
            pd.DataFrame(rows).to_csv(path,index=False)
            print('Pilot completed:',case['name'],seed,flush=True)
    df=pd.DataFrame(rows);df['score']=df.T_train**(2/3)*df.loss
    scores=df.groupby(['case','c'],as_index=False).score.mean()
    choices=scores.loc[scores.groupby('case').score.idxmin()]
    choices.to_csv(OUT/'choices.csv',index=False)
    pd.DataFrame(constants).to_csv(OUT/'constant_policies.csv',index=False)
    selected=df.merge(choices[['case','c']],on=['case','c'])
    selected.groupby(['case','T_train'],as_index=False)[['loss','SR','SR_gap','SR_star','complexity']].mean().to_csv(OUT/'pilot_summary.csv',index=False)
    config['status']='complete';(OUT/'config.json').write_text(json.dumps(config,indent=2))
    print(pd.DataFrame(constants).to_string(index=False),flush=True)
    print(choices.to_string(index=False),flush=True)

if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):main()
