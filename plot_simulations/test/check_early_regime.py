"""Diagnostico esplorativo del rumore e della penalty sui soli piloti.

La variante fixed_SR cambia solo la ripartizione del rischio. La variante
lower_total_noise conserva la media dei rendimenti e riduce entrambe le
varianze; il nuovo oracle è 2/(1+gamma) volte beta e lo Sharpe cambia.
Nessun risultato di questo diagnostico sostituisce le economie principali.
"""

import json
import time

import numpy as np
import pandas as pd
from numba import set_num_threads
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from experiment_common import OUT, sim, FEATURES, population_benchmark, evaluate_population
from calibrate_kernel import scaling
from paper_numerics import ridge_from_moments
from simulation_numerics import periodic_managed_returns, conditional_policy_moments

SIZES = [20,50,100,200,450,1000,2200,5000,10000]
SEEDS = [20042,20043,20044,20045]
FACTORS = [.1,.3,1.,3.]
SCENARIOS = [('baseline',1.),('fixed_SR',.25),('fixed_SR',.01),
             ('lower_total_noise',.25),('lower_total_noise',.01)]


def evaluate(coefficients, benchmark, scenario, variance):
    # M_actual = a M_base(sigma_effective), mu_actual = mu_base.
    # Hence W*_actual = W*_base / a, and regret_actual = regret_base / a.
    a = (1+variance)/2 if scenario == 'lower_total_noise' else 1.
    scale = 1/a
    sigma_effective = np.sqrt(variance/a)
    Z,B,freq,scales,_ = benchmark
    shift,risk = conditional_policy_moments(Z,B,freq,scales,coefficients/scale,sigma_effective)
    shift = shift.mean(axis=0); risk = risk.mean(axis=0)
    mean = scale*(.5+shift)
    second = scale*(.5+2*shift+risk)
    sr = np.sqrt(12)*mean/np.sqrt(second-mean**2)
    sr_star = np.sqrt(12/variance) if scenario == 'lower_total_noise' else np.sqrt(12)
    regret = scale*risk
    assert np.all(regret >= 0) and np.all(sr <= sr_star+1e-10)
    return dict(regret=regret, SR=sr, SR_gap=sr_star-sr, SR_star=sr_star,
                Q_star=1-.5*scale, oracle_scale=scale)


def main():
    N=30; rho=.5; ell=8.
    multiplier=float(pd.read_csv(OUT/'choices.csv').set_index('N').loc[N,'c'])*ell**(-6)
    ratio=scaling(ell)
    config=dict(status='running',scope='exploratory pilots only; main estimates unchanged',
        N=N,rho=rho,ell=ell,training_sizes=SIZES,seeds=SEEDS,
        scenarios=SCENARIOS,lambda_factors=FACTORS,validation_seed=93091,
        validation_states=1024,criterion='mean T^(2/3) regret, all declared T; slopes not selected',
        noise_interpretation='fixed_SR reallocates common/idiosyncratic risk; lower_total_noise changes the oracle',
        final_data_used_for_selection=False)
    (OUT/'early_regime_config.json').write_text(json.dumps(config,indent=2))
    path=OUT/'early_regime_pilots.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={(int(r['seed']),r['scenario'],float(r['noise_variance'])) for r in rows}
    benchmark=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,power=10,scramble_seed=93091)
    began=time.perf_counter()
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        Z=sim.Z_process(max(SIZES),N,3,rho,rng)
        B=sim.betas(Z,sim.delta,sim.a,sim.M,sim.s)
        premium,base_factor_variance=sim.factor_moments(B,1.)
        eta=rng.choice([-1,1],size=len(Z)); xi=rng.choice([-1,1],size=B.shape)
        for scenario,variance in SCENARIOS:
            if (seed,scenario,variance) in done:
                continue
            if scenario=='lower_total_noise':
                factor_variance=variance*base_factor_variance
                oracle_scale=2/(1+variance)
            else:
                _,factor_variance=sim.factor_moments(B,np.sqrt(variance))
                oracle_scale=1.
            # Check the exact normal equation for the oracle in every simulated state.
            squared=np.sum(B*B,axis=1)
            eigenvalue=(premium**2+factor_variance)*squared+variance
            np.testing.assert_allclose(eigenvalue*oracle_scale/N,premium,rtol=2e-14)
            R=B*(premium+np.sqrt(factor_variance)*eta)[:,None]+np.sqrt(variance)*xi
            G=periodic_managed_returns(Z,R,FEATURES.frequencies,FEATURES.scales)
            candidates=[]; labels=[]
            for n in SIZES:
                H=G[:n]*ratio
                dual=n<len(ratio)
                gram=H@H.T if dual else H.T@H
                spectrum,vectors=eigh(gram,check_finite=False)
                spectrum=np.maximum(spectrum,0.)
                target=np.ones(n) if dual else H.sum(axis=0)
                penalties=multiplier*np.asarray(FACTORS)*n**(-2/3)
                solution=vectors@((vectors.T@target)[:,None]/(spectrum[:,None]+n*penalties))
                theta=(H.T@solution if dual else solution)*ratio[:,None]
                if seed==SEEDS[0] and n in [20,1000]:
                    reference,_=ridge_from_moments(G[:n].T@G[:n]/n,G[:n].mean(axis=0),penalties[0]/ratio**2)
                    np.testing.assert_allclose(theta[:,0],reference,rtol=3e-5,atol=3e-7)
                candidates.extend(theta.T)
                labels.extend((n,fac,float(pen)) for fac,pen in zip(FACTORS,penalties))
            coefficients=np.column_stack(candidates)
            values=evaluate(coefficients,benchmark,scenario,variance)
            if scenario=='baseline' and seed==SEEDS[0]:
                reference=evaluate_population(coefficients,benchmark)
                np.testing.assert_allclose(values['regret'],reference['regret'],rtol=1e-12,atol=1e-14)
                np.testing.assert_allclose(values['SR'],reference['SR_hat'],rtol=1e-12,atol=1e-14)
            for j,(n,fac,pen) in enumerate(labels):
                rows.append(dict(N=N,rho=rho,seed=seed,scenario=scenario,noise_variance=variance,
                    T_train=n,lambda_factor=fac,lambda_reg=pen,regret=values['regret'][j],
                    SR=values['SR'][j],SR_gap=values['SR_gap'][j],
                    relative_SR_gap=values['SR_gap'][j]/values['SR_star'],
                    SR_star=values['SR_star'],Q_star=values['Q_star'],oracle_scale=values['oracle_scale']))
            pd.DataFrame(rows).to_csv(path,index=False)
            print(f'Pilot {seed}, {scenario}, variance={variance}: {time.perf_counter()-began:.1f}s',flush=True)
    df=pd.DataFrame(rows)
    assert len(df)==len(SEEDS)*len(SCENARIOS)*len(SIZES)*len(FACTORS)
    df['score']=df.T_train**(2/3)*df.regret
    scores=df.groupby(['scenario','noise_variance','lambda_factor'],as_index=False).score.mean()
    selected=scores.loc[scores.groupby(['scenario','noise_variance']).score.idxmin()]
    selected.to_csv(OUT/'early_regime_choices.csv',index=False)
    curves=df.merge(selected[['scenario','noise_variance','lambda_factor']],on=['scenario','noise_variance','lambda_factor'])
    curves=curves.groupby(['scenario','noise_variance','lambda_factor','T_train'],as_index=False)[
        ['regret','SR_gap','relative_SR_gap','SR_star','Q_star']].mean()
    curves.to_csv(OUT/'early_regime_summary.csv',index=False)
    rates=[]
    for key,g in curves.groupby(['scenario','noise_variance','lambda_factor']):
        for start,end in [(20,200),(200,2200),(1000,10000)]:
            g1=g[g.T_train.between(start,end)]
            for metric in ['regret','SR_gap']:
                slope=np.polyfit(np.log(g1.T_train),np.log(g1[metric]),1)[0]
                rates.append(dict(scenario=key[0],noise_variance=key[1],lambda_factor=key[2],
                    T_min=start,T_max=end,metric=metric,slope=slope,points=len(g1)))
    pd.DataFrame(rates).to_csv(OUT/'early_regime_rates.csv',index=False)
    config.update(status='complete',normal_equation_verified=True,baseline_evaluator_verified=True,
        solver_cross_checked=True,policies=len(df),unique_pilot_seeds=len(SEEDS),
        no_claim_of_independent_confirmation=True)
    (OUT/'early_regime_config.json').write_text(json.dumps(config,indent=2))
    print(selected.to_string(index=False),flush=True)
    print(pd.DataFrame(rates).to_string(index=False),flush=True)


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
