"""Conferma fuori dai piloti, a parametri fissati, di sigma_eps^2=.01.

Le 32 storie usano i seed finali già dichiarati, disgiunti dai quattro piloti.
DGP con discriminante zero: cambia la ripartizione del rischio, non l'oracle.
Tutti i punti sono conservati; nessun fit della pendenza sceglie i parametri.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from experiment_common import OUT as BASE, ROOT, SIZES, FINAL_SEEDS, FEATURES, sim, population_benchmark, evaluate_population
from calibrate_kernel import scaling
from paper_numerics import ridge_from_moments
from simulation_numerics import fit_ridge
from prepare_paper_results import bootstrap_curves

OUT=ROOT/'results_simulations/test_noise_sensitivity'
TIMES=SIZES[SIZES<=10000]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/'policies').mkdir(exist_ok=True)
    choice=pd.read_csv(BASE/'early_regime_choices.csv')
    comparable=choice[choice.scenario.isin(['baseline','fixed_SR'])]
    selected=comparable.loc[comparable.score.idxmin()]
    factor=float(selected.lambda_factor)
    variance=float(selected.noise_variance); N=30; rho=.5; ell=8.
    multiplier=float(pd.read_csv(BASE/'choices.csv').set_index('N').loc[N,'c'])*ell**(-6)*factor
    ratio=scaling(ell)
    config=dict(status='running',N=N,rho=rho,sigma_eps_squared=variance,lambda_factor=factor,
        multiplier=multiplier,ell=ell,b=2,T_train=TIMES.tolist(),seeds=FINAL_SEEDS,
        pilot_seeds=[20042,20043,20044,20045],selection='fixed before confirmation, minimum integrated pilot loss',
        scope='sensitivity check at N=30,rho=.5; baseline five-economy figures retained',
        oracle_SR=float(np.sqrt(12)),oracle_Q=.5,oracle_policy='beta(z)',
        factor_variance='N^2/(4*(B.T B)^2) - sigma_eps_squared/(B.T B)',
        evaluation_states=2048,evaluation_seed=83091)
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    path=OUT/'trials.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    completed={int(r['seed']) for r in rows}
    benchmark=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,power=11,scramble_seed=83091)
    started=time.perf_counter()
    original=sim.sigma_eps
    try:
        sim.sigma_eps=np.sqrt(variance)
        for seed in FINAL_SEEDS:
            if seed in completed:
                continue
            G=sim._training_history(16000,N,rho,0,seed,sim.M,FEATURES)
            policies=[];complexities=[]
            for n in TIMES:
                penalty=multiplier*n**(-2/3)
                if n<999:
                    theta,c=fit_ridge(G[:n]*ratio,penalty); theta*=ratio
                else:
                    theta,c=ridge_from_moments(G[:n].T@G[:n]/n,G[:n].mean(axis=0),penalty/ratio**2)
                policies.append(theta);complexities.append(c)
            del G
            coefficients=np.column_stack(policies)
            values=evaluate_population(coefficients,benchmark,sigma_eps=np.sqrt(variance))
            np.savez_compressed(OUT/'policies'/f'seed{seed}.npz',T_train=TIMES,coefficients=coefficients)
            for j,n in enumerate(TIMES):
                rows.append(dict(N=N,rho=rho,seed=seed,T_train=int(n),lambda_reg=multiplier*n**(-2/3),
                    sigma_eps_squared=variance,SR_hat=values['SR_hat'][j],SR_gap=values['SR_gap'][j],
                    Q_hat=values['Q_hat'][j],regret=values['regret'][j],complexity=complexities[j]))
            pd.DataFrame(rows).to_csv(path,index=False)
            if len(rows)//len(TIMES)%8==0:
                print(f'Conferma: {len(rows)//len(TIMES)}/32; {time.perf_counter()-started:.1f}s',flush=True)
    finally:
        sim.sigma_eps=original
    data=pd.DataFrame(rows)
    assert len(data)==32*len(TIMES)
    baseline=pd.read_csv(BASE/'Q_trials.csv')
    baseline=baseline[(baseline.N==N)&(baseline.rho==rho)&(baseline.T_train<=10000)].copy()
    baseline['sigma_eps_squared']=1.
    data=pd.concat([baseline[data.columns],data],ignore_index=True)
    summaries=[];rates=[]
    for variance,g in data.groupby('sigma_eps_squared'):
        summary,draws=bootstrap_curves(g,'T_train',{'regret':'loss','SR_gap':'SR_gap'},np.random.default_rng(70521))
        summary['sigma_eps_squared']=variance
        summaries.append(summary)
        for start,end in [(20,200),(200,2200),(200,10000),(1000,10000)]:
            mask=summary.T_train.between(start,end)
            log_time=np.log(summary.loc[mask,'T_train']);log_time=log_time-log_time.mean()
            for metric in ['loss','SR_gap']:
                boot=np.log(draws[metric][:,mask])@log_time/(log_time@log_time)
                slope=np.log(summary.loc[mask,metric])@log_time/(log_time@log_time)
                lower,upper=np.quantile(boot,[.025,.975])
                rates.append(dict(sigma_eps_squared=variance,metric=metric,T_min=start,T_max=end,
                    slope=slope,lower=lower,upper=upper,points=int(mask.sum()),histories=32))
    data.to_csv(OUT/'comparison_trials.csv',index=False)
    pd.concat(summaries,ignore_index=True).to_csv(OUT/'summary.csv',index=False)
    pd.DataFrame(rates).to_csv(OUT/'rates.csv',index=False)
    # Valutazione più fine su due storie e quattro T, dichiarati prima del confronto.
    selected=[20,200,1000,10000];checks=[]
    for scramble in [83091,83092]:
        fine=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,power=13,scramble_seed=scramble)
        for seed in FINAL_SEEDS[:2]:
            with np.load(OUT/'policies'/f'seed{seed}.npz') as saved:
                theta=saved['coefficients'][:,np.isin(saved['T_train'],selected)]
            values=evaluate_population(theta,fine,sigma_eps=.1)
            ref=data[(data.seed==seed)&(data.sigma_eps_squared==.01)&data.T_train.isin(selected)].sort_values('T_train')
            relative=abs(values['SR_gap']/ref.SR_gap.to_numpy()-1)
            checks.extend(dict(seed=seed,T_train=n,scramble=scramble,relative_SR_gap_change=float(error))
                          for n,error in zip(selected,relative))
    pd.DataFrame(checks).to_csv(OUT/'quadrature_checks.csv',index=False)
    config.update(status='complete',final_histories=32,bootstrap_histories=4000,
        calibration_and_confirmation_disjoint=True,normal_equation_verified=True,
        max_checked_relative_QMC_change=max(r['relative_SR_gap_change'] for r in checks))
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    print(pd.DataFrame(rates).to_string(index=False),flush=True)


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
