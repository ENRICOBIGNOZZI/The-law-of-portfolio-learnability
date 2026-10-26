"""Confronto di norme Sobolev equivalenti sui soli piloti indipendenti.

Stessi DGP, feature span, seed e b=2. Cambiano ell e la scala della penalty.
La selezione minimizza loss di validazione integrata su stati Sobol indipendenti;
nessuna pendenza o Sharpe finale entra nel criterio.
"""

import json
import numpy as np
import pandas as pd
from numba import set_num_threads
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits

from experiment_common import OUT,sim,FEATURES,population_benchmark,evaluate_population
from kernels import periodic_sobolev_features

ELLS=[1.,2.,4.,8.]
C_GRID=np.logspace(-1,1,9)
SIZES=[1500,5000,16000,54000]
SEEDS=[20042,20043,20044,20045]


def scaling(ell):
    features=periodic_sobolev_features(3,M=1000,s=3,ell=ell)
    ratio=features.scales/FEATURES.scales
    return np.r_[1.,ratio,ratio]


def main():
    OUT.mkdir(exist_ok=True)
    settings=dict(ell_grid=ELLS,c_grid=C_GRID.tolist(),T_train=SIZES,seeds=SEEDS,
        validation_power=10,validation_seed=93091,criterion='mean T^(2/3) times population validation regret',
        penalty='c * ell^(-6) * T^(-2/3)',selection='independent pilot histories only; no final slopes')
    (OUT/'pilot_config.json').write_text(json.dumps(settings,indent=2))
    rows=[]
    for N in [10,30,100]:
        benchmark=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,
                                       power=10,scramble_seed=93091)
        for seed in SEEDS:
            G=sim._training_history(54000,N,.5,0,seed,sim.M,FEATURES)
            for n in SIZES:
                second=G[:n].T@G[:n]/n
                mean=G[:n].mean(axis=0)
                policies=[]
                labels=[]
                for ell in ELLS:
                    ratio=scaling(ell)
                    values,vectors=eigh(second*ratio[:,None]*ratio[None,:],check_finite=False)
                    values=np.maximum(values,0)
                    penalties=C_GRID*ell**(-6)*n**(-2/3)
                    theta=vectors@((vectors.T@(mean*ratio))[:,None]/(values[:,None]+penalties))
                    policies.extend((theta*ratio[:,None]).T)
                    labels.extend([(ell,float(c)) for c in C_GRID])
                values=evaluate_population(np.column_stack(policies),benchmark)
                for j,(ell,c) in enumerate(labels):
                    rows.append(dict(N=N,rho=.5,seed=seed,T_train=n,ell=ell,c=c,
                        Q_validation=values['Q_hat'][j],regret=values['regret'][j],
                        SR_validation=values['SR_hat'][j],score=n**(2/3)*values['regret'][j]))
            pd.DataFrame(rows).to_csv(OUT/'pilot_results.csv',index=False)
            print(f'Kernel pilot N={N}, seed={seed} completato.',flush=True)
    results=pd.DataFrame(rows)
    averages=results.groupby(['N','ell','c'],as_index=False).score.mean()
    best=averages.loc[averages.groupby(['N','ell']).score.idxmin()]
    # Un ell globale; c puo' differire per N. Le tre rho useranno la stessa
    # norma e lo stesso c a N fissato, per un confronto della dipendenza pulito.
    aggregate=best.groupby('ell').score.mean()
    chosen=float(aggregate.idxmin())
    choices=best[best.ell==chosen].copy()
    choices.to_csv(OUT/'choices.csv',index=False)
    best.to_csv(OUT/'all_kernel_scores.csv',index=False)
    print('Global ell:',chosen,'; aggregate scores:',aggregate.to_dict(),flush=True)
    print(choices.to_string(index=False),flush=True)


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
