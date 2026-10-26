"""Convergenza QMC su policy finali salvate, senza rigenerare o rifittare storie.

Controlla due seed per economia, orizzonti estremi del rate e tre lambda del
profilo. La scelta e' fissata qui prima di vedere i valori. Confronta due
scramble indipendenti di 8192 stati con la valutazione finale a 2048 stati.
"""

import json

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from experiment_common import ROOT, OUT, ECONOMIES, SIZES, PROFILE_T, sim, population_benchmark, evaluate_population

OUT=ROOT/'results_simulations/test_kernel_alignment'


def main():
    frame=pd.read_csv(OUT/'Q_trials.csv')
    profiles=pd.read_csv(OUT/'lambda_profiles_by_economy.csv')
    economies=[tuple(e) for e in json.loads((OUT/'config.json').read_text())['economies']]
    selected=[]
    for N,rho in economies:
        sources=sorted((OUT/'policies').glob(f'N{N}_rho{rho:g}_seed*.npz'))[:2]
        if len(sources)!=2:
            raise RuntimeError('Servono almeno due cache finali per economia.')
        for source in sources:
            seed=int(source.stem.split('seed')[-1])
            saved=np.load(source)
            coefficients=saved['coefficients']
            penalties=saved['profile_lambda']
            g=frame[(frame.N==N)&(frame.rho==rho)&(frame.seed==seed)]
            pg=profiles[(profiles.N==N)&(profiles.rho==rho)&(profiles.seed==seed)]
            baseline=int(np.argmin(abs(penalties-g[g.T_train==PROFILE_T].lambda_reg.iloc[0])))
            for n in [20,100,5000,PROFILE_T]:
                j=int(np.flatnonzero(SIZES==n)[0]); row=g[g.T_train==n].iloc[0]
                selected.append(dict(N=N,rho=rho,seed=seed,T_train=n,kind='rate',
                    lambda_reg=row.lambda_reg,SR=row.SR_hat,Q=row.Q_hat,theta=coefficients[:,j]))
            for j in sorted({0,baseline,len(penalties)-1}):
                row=pg.iloc[np.argmin(abs(pg.lambda_reg.to_numpy()-penalties[j]))]
                selected.append(dict(N=N,rho=rho,seed=seed,T_train=PROFILE_T,kind='profile',
                    lambda_reg=penalties[j],SR=row.SR_population,Q=row.Q_population,
                    theta=coefficients[:,len(SIZES)+j]))
    rows=[]
    for N in sorted({N for N,rho in economies}):
        entries=[r for r in selected if r['N']==N]
        theta=np.column_stack([r['theta'] for r in entries])
        for power,scramble in [(11,83091),(13,83091),(13,83092)]:
            benchmark=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,
                sim.M_features,sim.ell,power=power,scramble_seed=scramble)
            values=evaluate_population(theta,benchmark)
            for j,entry in enumerate(entries):
                if power==11:
                    np.testing.assert_allclose(values['SR_hat'][j],entry['SR'],atol=2e-12,rtol=0)
                    np.testing.assert_allclose(values['Q_hat'][j],entry['Q'],atol=2e-12,rtol=0)
                else:
                    record={k:v for k,v in entry.items() if k!='theta'}
                    record.update(points=2**power,scramble=scramble,
                        SR_refined=values['SR_hat'][j],Q_refined=values['Q_hat'][j],
                        delta_SR=values['SR_hat'][j]-entry['SR'],
                        delta_Q=values['Q_hat'][j]-entry['Q'])
                    rows.append(record)
            print(f'QMC check N={N}, states={2**power}, scramble={scramble}',flush=True)
    checks=pd.DataFrame(rows)
    checks.to_csv(OUT/'quadrature_checks.csv',index=False)
    rates=checks[checks.kind=='rate'].copy()
    rates['relative_SR_gap_change']=abs(rates.delta_SR)/(np.sqrt(12)-rates.SR)
    stats=dict(status='completed',selected_policies=len(selected),
        production_evaluation_reproduced=True,base_states=2048,refined_states=8192,
        independent_refined_scrambles=[83091,83092],
        max_rate_relative_gap_change=float(rates.relative_SR_gap_change.max()),
        max_rate_absolute_SR_change=float(abs(rates.delta_SR).max()),
        scope='two cached histories per economy; convergence diagnostic, not a deterministic quadrature error bound')
    (OUT/'quadrature_verification.tmp.json').write_text(json.dumps(stats,indent=2))
    (OUT/'quadrature_verification.tmp.json').replace(OUT/'quadrature_verification.json')
    print(json.dumps(stats,indent=2))


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
