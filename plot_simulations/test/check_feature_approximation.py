"""Misura il residuo del target beta dopo la proiezione sulle feature disponibili."""

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from experiment_common import ROOT,OUT,sim,FEATURES,population_benchmark,evaluate_population

OUT=ROOT/"results_simulations/test_kernel_alignment"


def main():
    theta=np.zeros(999)
    theta[0]=1
    for j,mode in enumerate(FEATURES.frequencies):
        if np.count_nonzero(mode)==1:
            d=int(np.flatnonzero(mode)[0]); m=int(mode[d])
            theta[1+j]=sim.delta*sim.a[d]/(m**3.5*np.log(m+1)*FEATURES.scales[j])
    rows=[]
    for N in [10,15,30]:
        benchmark=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,
            sim.M_features,sim.ell,power=11,scramble_seed=83091)
        values=evaluate_population(theta[:,None],benchmark)
        rows.append(dict(N=N,features=999,target_projection_regret=values['regret'][0],
            target_projection_SR_gap=values['SR_gap'][0]))
    pd.DataFrame(rows).to_csv(OUT/'feature_approximation.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
