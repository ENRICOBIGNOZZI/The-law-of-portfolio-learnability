"""Estende solo il bordo della griglia per N=10, sempre sugli stessi piloti."""

import numpy as np
import json
import pandas as pd
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from numba import set_num_threads
from calibrate_kernel import OUT,ELLS,SIZES,SEEDS,FEATURES,sim,scaling,population_benchmark,evaluate_population


def main():
    old=pd.read_csv(OUT/'pilot_results.csv')
    extras=np.array([17.78279410038923,31.622776601683793,56.23413251903491,100.])
    benchmark=population_benchmark(10,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,power=10,scramble_seed=93091)
    rows=[]
    for seed in SEEDS:
        G=sim._training_history(54000,10,.5,0,seed,sim.M,FEATURES)
        for n in SIZES:
            second,mean=G[:n].T@G[:n]/n,G[:n].mean(axis=0)
            policies=[];labels=[]
            for ell in ELLS:
                ratio=scaling(ell)
                values,vectors=eigh(second*ratio[:,None]*ratio[None,:],check_finite=False)
                values=np.maximum(values,0)
                theta=vectors@((vectors.T@(mean*ratio))[:,None]/(values[:,None]+extras*ell**(-6)*n**(-2/3)))
                policies.extend((theta*ratio[:,None]).T)
                labels.extend([(ell,float(c)) for c in extras])
            values=evaluate_population(np.column_stack(policies),benchmark)
            for j,(ell,c) in enumerate(labels):
                rows.append(dict(N=10,rho=.5,seed=seed,T_train=n,ell=ell,c=c,
                    Q_validation=values['Q_hat'][j],regret=values['regret'][j],
                    SR_validation=values['SR_hat'][j],score=n**(2/3)*values['regret'][j]))
        print(f'Extended grid seed={seed} completata.',flush=True)
    results=pd.concat([old,pd.DataFrame(rows)],ignore_index=True).drop_duplicates(['N','rho','seed','T_train','ell','c'])
    results.to_csv(OUT/'pilot_results.csv',index=False)
    averages=results.groupby(['N','ell','c'],as_index=False).score.mean()
    best=averages.loc[averages.groupby(['N','ell']).score.idxmin()]
    selected=float(best.groupby('ell').score.mean().idxmin())
    best.to_csv(OUT/'all_kernel_scores.csv',index=False)
    best[best.ell==selected].to_csv(OUT/'choices.csv',index=False)
    config=json.loads((OUT/'pilot_config.json').read_text())
    config['N10_additional_c_grid']=extras.tolist()
    (OUT/'pilot_config.json').write_text(json.dumps(config,indent=2))
    refs=[]
    for row in best[best.ell==selected].itertuples():
        g=results[(results.N==row.N)&(results.ell==row.ell)&np.isclose(results.c,row.c)].copy()
        g['gap']=1/(1+g.SR_validation**2/12)-.5
        means=g.groupby('T_train').gap.mean()
        refs.append(dict(N=int(row.N),ell=selected,c=row.c,
            A=float(np.exp(np.mean(np.log(means)+2/3*np.log(means.index))))))
    pd.DataFrame(refs).to_csv(OUT/'rate_reference.csv',index=False)
    print(best[best.ell==selected].to_string(index=False),flush=True)


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
