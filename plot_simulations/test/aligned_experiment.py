"""Esperimento corrente: 160 storie finali, kernel selezionato sui soli piloti.

Coordinate ell=1 per stabilita' numerica; la penalty diagonale implementa
esattamente il ridge nelle feature ell selezionate. Riparte dai checkpoint.
"""

import hashlib
import json
import sqlite3
import time

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from experiment_common import (ROOT, OUT, ECONOMIES, SIZES, FINAL_SEEDS,
    PROFILE_T, PROFILE_LAMBDA, POWER, FEATURES, sim, population_benchmark,
    evaluate_population, base_config)
from calibrate_kernel import OUT,scaling
from paper_numerics import ridge_from_moments
from simulation_numerics import periodic_managed_returns,fit_ridge

def export(db):
    rows=[];profiles=[]
    sensitivity=[]
    for N,rho,payload,profile in db.execute('SELECT N,rho,rows,profiles FROM final'):
        if (N,rho) in ECONOMIES:
            rows.extend(json.loads(payload));profiles.extend(json.loads(profile))
        else:
            sensitivity.extend(json.loads(payload))
    if sensitivity:
        pd.DataFrame(sensitivity).to_csv(OUT/'N100_finite_regime_diagnostic.csv',index=False)
    if rows:
        _,summary=sim._save_results(rows,OUT)
        summary[summary.N==30].to_csv(OUT/'Q_vs_rho.csv',index=False)
        pd.DataFrame(profiles).to_csv(OUT/'lambda_profiles_by_economy.csv',index=False)


def configuration(choices):
    ell=float(choices.ell.iloc[0]); assert choices.ell.nunique()==1
    multipliers={int(r.N):float(r.c) for r in choices.itertuples()}
    config=base_config()
    config.update(ell=ell,calibration='conditional population validation on independent pilot histories',
        calibration_source='pilot_results.csv; mean T^(2/3) regret; no final slopes in selection',
        calibration_seeds=[20042,20043,20044,20045],calibration_economies=[[10,.5],[15,.5],[30,.5],[100,.5]],
        calibration_histories=16,calibration_sizes=[1500,5000,16000,54000],
        penalty='c_N * ell^(-6) * T^(-2/3)',multipliers=multipliers,
        evaluation_coordinates='ell=1; equivalent diagonal penalty',
        final_histories=160,original_histories_reused='128 at N=10/30; 32 new at N=15',rate_plot_T_min=int(SIZES[0]),
        economies=ECONOMIES,total_histories=176,
        profile_lambda_normalized=PROFILE_LAMBDA.tolist(),
        profile_lambda=(PROFILE_LAMBDA*ell**(-6)).tolist(),
        regime_selection='N=10,15,30; N=100 retained as finite-regime diagnostic')
    return config


def main():
    choices=pd.read_csv(OUT/'choices.csv')
    config=configuration(choices)
    ell=config['ell']; multipliers=config['multipliers']
    ratio=scaling(ell)
    encoded=json.dumps(config,sort_keys=True)
    db=sqlite3.connect(OUT/'checkpoints.sqlite3')
    db.execute('CREATE TABLE IF NOT EXISTS metadata(config TEXT)')
    previous=db.execute('SELECT config FROM metadata').fetchone()
    if previous is None:
        db.execute('INSERT INTO metadata VALUES (?)',(encoded,))
    elif previous[0]!=encoded:
        raise RuntimeError('Configurazione diversa dal checkpoint: nessuna sovrascrittura.')
    db.execute('CREATE TABLE IF NOT EXISTS final(N INTEGER,rho REAL,seed INTEGER,rows TEXT,profiles TEXT,PRIMARY KEY(N,rho,seed))')
    db.commit()
    (OUT/'config.json').write_text(json.dumps(config,indent=2))
    pd.DataFrame([dict(N=N,rho=rho,c=multipliers[N]*ell**(-6),
        c_normalized=multipliers[N],ell=ell) for N,rho in ECONOMIES]).to_csv(OUT/'calibration_choices.csv',index=False)
    if not (OUT/'protected_hashes.json').exists():
        names=['simulations.py','simulation_numerics.py','population_evaluation.py','kernels.py']
        hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in names}
        (OUT/'protected_hashes.json').write_text(json.dumps(hashes,indent=2))
    population={}
    for N in [10,15,30]:
        benchmark=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,power=POWER,scramble_seed=83091)
        Z,B,freq,scales,_=benchmark
        q=np.sum(B*B,axis=1)
        exposure=periodic_managed_returns(Z,B,freq,scales)
        weighted=exposure*np.sqrt((N*N/(2*q*q)-1/q)[:,None])
        second=weighted.T@weighted/len(Z)
        second.flat[::len(second)+1]+=np.r_[1.,scales**2/2,scales**2/2]/N
        c=multipliers[N]
        population[N]={int(n):ridge_from_moments(second,np.zeros(999),
            c*ell**(-6)*n**(-2/3)/ratio**2)[1] for n in SIZES}
    began=time.perf_counter()
    completed=sum((N,rho) in ECONOMIES for N,rho in db.execute('SELECT N,rho FROM final'))
    for trial,seed in enumerate(FINAL_SEEDS,1):
        for N,rho in ECONOMIES:
            if db.execute('SELECT 1 FROM final WHERE N=? AND rho=? AND seed=?',(N,rho,seed)).fetchone():
                continue
            G=sim._training_history(54000,N,rho,0,seed,sim.M,FEATURES)
            second=np.zeros((999,999));total=np.zeros(999);previous=0
            policies=[];complexities=[];c=multipliers[N]
            multiplier=c*ell**(-6)
            for n in SIZES:
                block=G[previous:n]
                second+=block.T@block;total+=block.sum(axis=0);previous=n
                penalty=multiplier*n**(-2/3)
                theta,complexity=ridge_from_moments(second/n,total/n,penalty/ratio**2)
                policies.append(theta);complexities.append(complexity)
                if n==PROFILE_T:
                    profile_penalties=np.sort(np.r_[PROFILE_LAMBDA*ell**(-6),penalty])
                    profile_policies=[];profile_complexities=[]
                    for lam in profile_penalties:
                        candidate,complexity=ridge_from_moments(second/n,total/n,lam/ratio**2)
                        profile_policies.append(candidate);profile_complexities.append(complexity)
                if trial==1 and n in [200,PROFILE_T]:
                    ref,cref=fit_ridge(G[:n]*ratio,penalty)
                    np.testing.assert_allclose(theta,ref*ratio,rtol=2e-5,atol=2e-7)
                    np.testing.assert_allclose(complexities[-1],cref,rtol=2e-6,atol=2e-6)
            del G
            coefficients=np.column_stack(policies+profile_policies)
            cache=OUT/'policies';cache.mkdir(exist_ok=True)
            np.savez_compressed(cache/f'N{N}_rho{rho:g}_seed{seed}.npz',coefficients=coefficients,
                T_train=SIZES,profile_lambda=profile_penalties)
            benchmark=population_benchmark(N,sim.delta,tuple(sim.a),sim.M,sim.s,1000,1.,power=POWER,scramble_seed=83091)
            values=evaluate_population(coefficients,benchmark)
            rows=[]
            for j,n in enumerate(SIZES):
                rows.append(dict(N=N,rho=rho,trial=trial,seed=seed,T_train=int(n),
                    lambda_reg=multiplier*n**(-2/3),lambda_multiplier=multiplier,c_normalized=c,ell=ell,
                    delta=sim.delta,sigma_eps=1.,evaluation_states=2**POWER,SR_star=sim.SR_ann,Q_star=.5,b=2,
                    M_fourier=1000,M_features=999,Q_hat=values['Q_hat'][j],regret=values['regret'][j],
                    SR_hat=values['SR_hat'][j],SR_gap=values['SR_gap'][j],complexity=complexities[j],
                    complexity_population=population[N][int(n)],trials_target=32))
            profiles=[]
            for j,lam in enumerate(profile_penalties):
                profiles.append(dict(N=N,rho=rho,seed=seed,T_train=PROFILE_T,lambda_reg=lam,
                    complexity=profile_complexities[j],SR_population=values['SR_hat'][len(SIZES)+j],
                    Q_population=values['Q_hat'][len(SIZES)+j],SR_star=sim.SR_ann,
                    baseline=bool(np.isclose(lam,multiplier*PROFILE_T**(-2/3),rtol=1e-12,atol=0))))
            db.execute('INSERT INTO final VALUES (?,?,?,?,?)',(N,rho,seed,
                json.dumps(rows,default=lambda v:v.item()),json.dumps(profiles,default=lambda v:v.item())))
            db.commit();completed+=1
            print(f'ALIGNED {completed}/160 N={N}, rho={rho:g}, seed={seed}; {time.perf_counter()-began:.1f}s',flush=True)
            if completed%5==0:
                export(db)
                (OUT/'run_status.json').write_text(json.dumps(dict(status='running',completed=completed,total=160)))
    export(db)
    hashes=json.loads((OUT/'protected_hashes.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in hashes.items())
    (OUT/'run_status.json').write_text(json.dumps(dict(status='complete',completed=160,total=160,
        calibration=16,original_histories_reused=True,protected_files_unchanged=True)))
    print('COMPLETE: 160 storie finali, risultati esportati.',flush=True)


if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
