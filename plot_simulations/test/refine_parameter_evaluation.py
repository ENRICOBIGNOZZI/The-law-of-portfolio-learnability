"""Refine test integration only; no retraining, selection, or new histories.

Average conditional FIRST/SECOND moments over two independent Sobol scrambles,
then form SR. Bootstrap bands remain MC-only, conditional on this quadrature.
"""
import json
import time
import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from check_parameter_regimes import OUT,CASES,TIMES,FEATURES,benchmark,moments
from confirm_parameter_regimes import DESIGN,SEEDS,summarize
from simulation_numerics import conditional_policy_moments

POWER=17
SCRAMBLES=[73091,83092]


def integrated(theta,case,seed):
    Z,B=benchmark(case,power=POWER,seed=seed)
    _,_,eps2,oracle_scale=moments(B,case)
    h=np.zeros(theta.shape[1]);risk=h.copy()
    for start in range(0,len(Z),4096):
        shift,r=conditional_policy_moments(Z[start:start+4096],B[start:start+4096],
            FEATURES.frequencies,FEATURES.scales,theta/oracle_scale,np.sqrt(eps2*oracle_scale))
        h+=shift.sum(0);risk+=r.sum(0)
    h/=len(Z);risk/=len(Z)
    mean=oracle_scale*(.5+h)
    second=oracle_scale*(.5+2*h+risk)
    return mean,second,oracle_scale*risk


def main():
    cases={c['name']:c for c in CASES}
    df=pd.read_csv(OUT/'confirmation_trials.csv').set_index(['case','rho','seed','T_train'])
    rows=[];began=time.perf_counter()
    progress=OUT/'integration_status.json'
    progress.write_text(json.dumps(dict(status='running',states=2**POWER,scrambles=SCRAMBLES),indent=2))
    for name,rho in DESIGN:
        case=cases[name]
        theta=np.column_stack([np.load(OUT/'policies'/f'{name}_rho{rho:g}_seed{seed}.npz')['theta'] for seed in SEEDS])
        estimates=[integrated(theta,case,seed) for seed in SCRAMBLES]
        mean=(estimates[0][0]+estimates[1][0])/2
        second=(estimates[0][1]+estimates[1][1])/2
        loss=(estimates[0][2]+estimates[1][2])/2
        sr=np.sqrt(12)*mean/np.sqrt(second-mean**2)
        star=np.sqrt(12/case['gamma'])
        assert np.all(sr<=star) and np.all(loss>=0)
        for j,(seed,n) in enumerate((seed,n) for seed in SEEDS for n in TIMES):
            key=(name,rho,seed,n)
            df.loc[key,['SR','SR_gap','loss']]=[sr[j],star-sr[j],loss[j]]
            gap_each=[star-np.sqrt(12)*m[j]/np.sqrt(s[j]-m[j]**2) for m,s,_ in estimates]
            rows.append(dict(case=name,rho=rho,seed=seed,T_train=n,
                relative_gap_discrepancy=abs(gap_each[0]-gap_each[1])/(star-sr[j]),
                relative_loss_discrepancy=abs(estimates[0][2][j]-estimates[1][2][j])/loss[j],
                SR_gap=star-sr[j],SR_gap_scramble1=gap_each[0],SR_gap_scramble2=gap_each[1],
                loss_scramble1=estimates[0][2][j],loss_scramble2=estimates[1][2][j]))
        print(f'Refined {name}, rho={rho}: {time.perf_counter()-began:.1f}s',flush=True)
    df.reset_index().to_csv(OUT/'confirmation_trials.csv',index=False)
    checks=pd.DataFrame(rows);checks.to_csv(OUT/'integration_checks.csv',index=False)
    summarize()
    means=checks.groupby(['case','rho','T_train']).mean(numeric_only=True)
    summary=pd.read_csv(OUT/'summary.csv').set_index(['case','rho','T_train'])
    means['relative_gap_difference']=(means.SR_gap_scramble1-means.SR_gap_scramble2).abs()/means.SR_gap
    means['relative_loss_difference']=2*(means.loss_scramble1-means.loss_scramble2).abs()/(means.loss_scramble1+means.loss_scramble2)
    means['gap_difference_vs_CI']=(means.SR_gap_scramble1-means.SR_gap_scramble2).abs()/(summary.SR_gap_upper-summary.SR_gap_lower)
    means['loss_difference_vs_CI']=(means.loss_scramble1-means.loss_scramble2).abs()/(summary.loss_upper-summary.loss_lower)
    means.reset_index().to_csv(OUT/'integration_curve_checks.csv',index=False)
    config=json.loads((OUT/'confirmation_config.json').read_text())
    config.update(evaluation_states=2*2**POWER,evaluation_scrambles=SCRAMBLES,
                  evaluation='pooled conditional moments across independent scrambles',
                  integration_diagnostic='integration_checks.csv; MC intervals exclude numerical integration error')
    (OUT/'confirmation_config.json').write_text(json.dumps(config,indent=2))
    progress.write_text(json.dumps(dict(status='complete',states_per_scramble=2**POWER,
        scrambles=SCRAMBLES,histories_retrained=0,max_policy_relative_gap_discrepancy=float(checks.relative_gap_discrepancy.max())),indent=2))
    print(checks.groupby('case')[['relative_gap_discrepancy','relative_loss_discrepancy']].max().to_string(),flush=True)

if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):main()
