"""Independent confirmation of the declared parameter sensitivity, <= 200 histories.

All six pilot scenarios are retained. Confirmation covers a common loading at
four rho, two N, and three total innovation variances. No final slope selects
parameters or removes observations.
"""
import json
import time
import hashlib
import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from check_parameter_regimes import (OUT, TIMES, CASES, benchmark, evaluate, history,
                                    fit_candidates, moments, FEATURES, ROOT)
from paper_numerics import ridge_from_moments
from calibrate_kernel import scaling

SEEDS=list(range(61042,61066))
DESIGN=[('heterogeneous_N5',r) for r in [0.,.5,.95,.995]]+[
    ('heterogeneous_N2',.5),('low_noise_N5',.5),('high_noise_N5',.5)]


def direct_check(theta,bench,case):
    Z,B=bench
    Z=Z[:32];B=B[:32];theta=theta[:,[0,-1]]
    premium,factor2,eps2,oracle_scale=moments(B,case)
    W=(FEATURES(Z.reshape(-1,3))@theta).reshape(len(Z),case['N'],-1)/case['N']
    exposure=np.sum(W*B[:,:,None],axis=1)
    mu=(premium[:,None]*exposure).mean(0)
    second=((premium**2+factor2)[:,None]*exposure**2+eps2*np.sum(W**2,axis=1)).mean(0)
    ref=evaluate(theta,(Z,B),case)
    np.testing.assert_allclose(ref['SR'],np.sqrt(12)*mu/np.sqrt(second-mu**2),rtol=2e-12,atol=1e-12)
    np.testing.assert_allclose(ref['loss'],1-2*mu+second-case['gamma']/(1+case['gamma']),rtol=1e-10,atol=1e-12)


def summarize():
    df=pd.read_csv(OUT/'confirmation_trials.csv')
    summaries=[];rates=[]
    for (case,rho),g in df.groupby(['case','rho']):
        rng=np.random.default_rng(97144)
        weights=rng.multinomial(len(SEEDS),np.ones(len(SEEDS))/len(SEEDS),size=2000)/len(SEEDS)
        series={}
        for metric in ['SR','SR_gap','loss','complexity']:
            table=g.pivot(index='seed',columns='T_train',values=metric).reindex(index=SEEDS,columns=TIMES)
            assert not table.isna().any().any()
            draws=weights@table.to_numpy()
            series[metric]=(table.mean(0).to_numpy(),draws)
        for j,n in enumerate(TIMES):
            row=dict(case=case,rho=rho,N=int(g.N.iloc[0]),gamma=float(g.gamma.iloc[0]),T_train=n,
                     SR_star=float(g.SR_star.iloc[0]),replications=len(SEEDS))
            for metric,(mean,draws) in series.items():
                row[metric]=mean[j]
                row[metric+'_lower'],row[metric+'_upper']=np.quantile(draws[:,j],[.025,.975])
            summaries.append(row)
        for start,end in [(20,200),(200,2200),(1000,10000),(20,10000)]:
            mask=(np.array(TIMES)>=start)&(np.array(TIMES)<=end)
            x=np.log(np.array(TIMES)[mask]); x=x-x.mean()
            for metric in ['loss','SR_gap']:
                mean,draws=series[metric]
                slope=float(np.log(mean[mask])@x/(x@x))
                slopes=np.log(draws[:,mask])@x/(x@x)
                lo,hi=np.quantile(slopes,[.025,.975])
                rates.append(dict(case=case,rho=rho,metric=metric,T_min=start,T_max=end,slope=slope,lower=lo,upper=hi))
    pd.DataFrame(summaries).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(rates).to_csv(OUT/'rates.csv',index=False)
    diagnostics=pd.read_csv(OUT/'dependence_trials.csv')
    diagnostics.groupby(['case','rho','series','lag'],as_index=False).agg(mean=('acf','mean'),
                        std=('acf','std'),replications=('acf','size')).to_csv(OUT/'dependence_summary.csv',index=False)


def main():
    choices=pd.read_csv(OUT/'choices.csv').set_index('case').c.to_dict()
    cases={c['name']:c for c in CASES}
    protected=['simulations.py','kernels.py','population_evaluation.py','simulation_numerics.py']
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in protected}
    config=dict(status='running',seeds=SEEDS,design=DESIGN,T=TIMES,choices=choices,
                evaluation_states=8192,evaluation_seed=73091,
                pilot_histories=18,confirmation_histories=len(SEEDS)*len(DESIGN),
                selection='c chosen on three pilot seeds; same c for all rho at fixed economy',
                main_source_sha256=hashes,bootstrap='2000 whole-history resamples; pointwise 95% intervals')
    (OUT/'confirmation_config.json').write_text(json.dumps(config,indent=2))
    path=OUT/'confirmation_trials.csv'; diagpath=OUT/'dependence_trials.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    diagnostics=pd.read_csv(diagpath).to_dict('records') if diagpath.exists() else []
    done={(r['case'],float(r['rho']),int(r['seed'])) for r in rows}
    checks=[];started=time.perf_counter()
    (OUT/'policies').mkdir(exist_ok=True)
    for name,rho in DESIGN:
        case=cases[name];bench=benchmark(case,power=13,seed=73091)
        for seed in SEEDS:
            if (name,rho,seed) in done:continue
            G,diags=history(case,rho,seed)
            theta,labels=fit_candidates(G,[choices[name]])
            values=evaluate(theta,bench,case)
            if seed==SEEDS[0]:
                direct_check(theta,bench,case)
                ratio=scaling(8.)
                for j in [0,5]:
                    n,_,pen,comp=labels[j]
                    ref,cref=ridge_from_moments(G[:n].T@G[:n]/n,G[:n].mean(0),pen/ratio**2)
                    np.testing.assert_allclose(theta[:,j],ref,rtol=5e-5,atol=1e-5)
                    np.testing.assert_allclose(comp,cref,rtol=1e-7,atol=1e-6)
                # Independent scrambling AND 4x more states, not reused for tuning.
                refined=evaluate(theta,benchmark(case,power=15,seed=83092),case)
                for j,(n,_,_,_) in enumerate(labels):
                    checks.append(dict(case=name,rho=rho,T_train=n,SR_gap=values['SR_gap'][j],
                        SR_gap_refined=refined['SR_gap'][j],loss=values['loss'][j],loss_refined=refined['loss'][j]))
            tag=f'{name}_rho{rho:g}_seed{seed}'
            np.savez_compressed(OUT/'policies'/f'{tag}.npz',theta=theta,T=np.array(TIMES))
            for j,(n,c,pen,comp) in enumerate(labels):
                rows.append(dict(case=name,rho=rho,N=case['N'],gamma=case['gamma'],seed=seed,T_train=n,
                                 c=c,lambda_reg=pen,complexity=comp,
                                 **{k:float(v[j]) if np.ndim(v) else float(v) for k,v in values.items()}))
            diagnostics.extend(dict(case=name,rho=rho,seed=seed,**d) for d in diags)
            pd.DataFrame(rows).to_csv(path,index=False)
            pd.DataFrame(diagnostics).to_csv(diagpath,index=False)
        print(f'Confirmed {name}, rho={rho}: {time.perf_counter()-started:.1f}s',flush=True)
    if checks:pd.DataFrame(checks).to_csv(OUT/'quadrature_checks.csv',index=False)
    assert len(rows)==len(DESIGN)*len(SEEDS)*len(TIMES)
    summarize()
    after={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in protected}
    assert hashes==after
    config.update(status='complete',production_source_unchanged=True,
                  normal_equation_checked=True,direct_moment_check=True,solver_check=True)
    (OUT/'confirmation_config.json').write_text(json.dumps(config,indent=2))
    print('Confirmation complete; no final data used for tuning.',flush=True)

if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):main()
