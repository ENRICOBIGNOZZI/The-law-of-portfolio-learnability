"""Calibrazione indipendente per N=15, nel regime meno diversificato."""

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from calibrate_kernel import OUT,FEATURES,sim,scaling,population_benchmark,evaluate_population
from paper_numerics import ridge_from_moments


def main():
    ell=float(pd.read_csv(OUT/'choices.csv').ell.iloc[0]);ratio=scaling(ell)
    grid=np.logspace(-1,2,13);sizes=[1500,5000,16000,54000]
    benchmark=population_benchmark(15,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,power=10,scramble_seed=93091)
    rows=[]
    for seed in [20042,20043,20044,20045]:
        G=sim._training_history(54000,15,.5,0,seed,sim.M,FEATURES)
        for n in sizes:
            second=G[:n].T@G[:n]/n;mean=G[:n].mean(axis=0)
            policies=[ridge_from_moments(second,mean,c*ell**(-6)*n**(-2/3)/ratio**2)[0] for c in grid]
            values=evaluate_population(np.column_stack(policies),benchmark)
            for j,c in enumerate(grid):
                rows.append(dict(N=15,rho=.5,seed=seed,T_train=n,ell=ell,c=c,
                    Q_validation=values['Q_hat'][j],regret=values['regret'][j],
                    SR_validation=values['SR_hat'][j],score=n**(2/3)*values['regret'][j]))
        print('N=15 calibration seed',seed,flush=True)
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'N15_pilot_results.csv',index=False)
    scores=frame.groupby('c').score.mean()
    c=float(scores.idxmin())
    print('N15 selected kappa:',c,flush=True)
    g=frame[np.isclose(frame.c,c)].copy();g['gap']=1/(1+g.SR_validation**2/12)-.5
    means=g.groupby('T_train').gap.mean()
    print('Pilot slope diagnostic (not selection):',np.polyfit(np.log(means.index),np.log(means),1)[0],flush=True)
    pd.DataFrame([dict(N=15,ell=ell,c=c,score=float(scores.min()))]).to_csv(OUT/'N15_choice.csv',index=False)
    choices=pd.read_csv(OUT/'choices.csv')
    choices=pd.concat([choices[choices.N!=15],pd.DataFrame([dict(N=15,ell=ell,c=c,score=float(scores.min()))])],ignore_index=True)
    choices.to_csv(OUT/'choices.csv',index=False)
    A=float(np.exp(np.mean(np.log(means)+2/3*np.log(means.index))))
    refs=pd.read_csv(OUT/'rate_reference.csv')
    pd.concat([refs[refs.N!=15],pd.DataFrame([dict(N=15,ell=ell,c=c,A=A)])],ignore_index=True).to_csv(OUT/'rate_reference.csv',index=False)


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
