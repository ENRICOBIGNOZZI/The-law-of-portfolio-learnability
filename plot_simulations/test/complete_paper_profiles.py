"""Complete the selected DGP with population complexity and fixed-T lambda sweeps.

Reuses the 24 confirmed seeds: no new Monte Carlo histories and no retuning.
Population moments integrate shocks exactly; diagonal idiosyncratic terms are
integrated analytically under uniform characteristics. Two Sobol scrambles
integrate the common-factor terms. All profile endpoints are retained.
"""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh, eigh
from numba import set_num_threads
from threadpoolctl import threadpool_limits
from check_parameter_regimes import OUT,CASES,TIMES,FEATURES,benchmark,moments,history
from confirm_parameter_regimes import SEEDS
from calibrate_kernel import scaling
from paper_numerics import ridge_from_moments
from refine_parameter_evaluation import integrated
from simulation_numerics import periodic_managed_returns

NAMES=['heterogeneous_N2','heterogeneous_N5']
PROFILE_T=[200,10000]
LAMBDA_GRID=np.logspace(-14,-3,45)
SCRAMBLES=[73091,83092]
POWER=17


def operator(case,seed):
    path=OUT/f'population_operator_N{case["N"]}_seed{seed}.npz'
    if path.exists():
        r=np.load(path);return r['second'],r['mean']
    Z,B=benchmark(case,power=POWER,seed=seed)
    premium,factor2,eps2,_=moments(B,case)
    second=np.zeros((999,999));mean=np.zeros(999)
    for start in range(0,len(Z),4096):
        stop=min(start+4096,len(Z))
        X=periodic_managed_returns(Z[start:stop],B[start:stop],FEATURES.frequencies,FEATURES.scales)
        mean+=X.T@premium[start:stop]
        weighted=X*np.sqrt((premium**2+factor2)[start:stop,None])
        second+=weighted.T@weighted
    second/=len(Z);mean/=len(Z)
    diagonal=np.r_[1.,FEATURES.scales**2/2,FEATURES.scales**2/2]*eps2/case['N']
    second.flat[::1000]+=diagonal
    np.savez_compressed(path,second=second,mean=mean,states=len(Z))
    return second,mean


def evaluate_operator(theta,second,mean):
    mu=mean@theta; moment2=np.sum(theta*(second@theta),axis=0)
    sr=np.sqrt(12)*mu/np.sqrt(moment2-mu*mu)
    loss=.5-2*mu+moment2
    assert np.all(np.isfinite(sr)) and np.all(loss>0) and np.all(sr<np.sqrt(12))
    return sr,loss


def main():
    began=time.perf_counter();ratio=scaling(8.)
    cases={c['name']:c for c in CASES};choices=pd.read_csv(OUT/'choices.csv').set_index('case').c
    config=dict(status='running',N=[2,5],rho=.5,profile_T=PROFILE_T,seeds=SEEDS,
                lambda_grid=LAMBDA_GRID.tolist(),integration_states=2*2**POWER,
                scrambles=SCRAMBLES,existing_histories_reused=True,retuning=False)
    (OUT/'profile_config.json').write_text(json.dumps(config,indent=2))
    path=OUT/'profile_trials.csv'
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    done={(r['case'],int(r['seed'])) for r in rows}
    population=[];checks=[]
    (OUT/'profile_policies').mkdir(exist_ok=True)
    for name in NAMES:
        case=cases[name]
        operators=[operator(case,seed) for seed in SCRAMBLES]
        A=(operators[0][0]+operators[1][0])/2;m=(operators[0][1]+operators[1][1])/2
        spectra=[np.maximum(eigvalsh(a*ratio[:,None]*ratio[None,:],check_finite=False),0) for a,_ in operators]
        spectrum=np.maximum(eigvalsh(A*ratio[:,None]*ratio[None,:],check_finite=False),0)
        np.savez_compressed(OUT/f'population_operator_N{case["N"]}.npz',second=A,mean=m,spectrum=spectrum)
        pd.DataFrame({'rank':np.arange(1,len(spectrum)+1),'eigenvalue':spectrum[::-1]}).to_csv(OUT/f'population_spectrum_N{case["N"]}.csv',index=False)
        for n in TIMES:
            penalty=float(choices[name])*8**(-6)*n**(-2/3)
            cpop=np.sum(spectrum/(spectrum+penalty))
            c_each=[float(np.sum(s/(s+penalty))) for s in spectra]
            population.append(dict(case=name,N=case['N'],T_train=n,lambda_reg=penalty,
                complexity_population=cpop,complexity_scramble1=c_each[0],complexity_scramble2=c_each[1]))
        print(f'Population operator N={case["N"]}: {time.perf_counter()-began:.1f}s',flush=True)
        for seed in SEEDS:
            if (name,seed) in done:continue
            G,_=history(case,.5,seed)
            saved=np.load(OUT/'policies'/f'{name}_rho0.5_seed{seed}.npz')
            policies=[];labels=[]
            for n in PROFILE_T:
                selected=float(choices[name])*8**(-6)*n**(-2/3)
                penalties=np.unique(np.r_[LAMBDA_GRID,selected])
                if n<999:
                    H=G[:n]*ratio
                    eig,U=eigh(H@H.T,check_finite=False);eig=np.maximum(eig,0)
                    theta=H.T@(U@((U.T@np.ones(n))[:,None]/(eig[:,None]+n*penalties)))
                    theta*=ratio[:,None]
                    cemp=np.sum(eig[:,None]/(eig[:,None]+n*penalties),axis=0)
                else:
                    second=G[:n].T@G[:n]/n;mean=G[:n].mean(0)
                    solutions=[ridge_from_moments(second,mean,pen/ratio**2) for pen in penalties]
                    theta=np.column_stack([x[0] for x in solutions]);cemp=np.array([x[1] for x in solutions])
                j=int(np.flatnonzero(penalties==selected)[0]);jold=int(np.flatnonzero(saved['T']==n)[0])
                np.testing.assert_allclose(theta[:,j],saved['theta'][:,jold],rtol=8e-5,atol=2e-5)
                policies.extend(theta.T)
                labels.extend((n,float(pen),float(ce),float(np.sum(spectrum/(spectrum+pen))),bool(pen==selected))
                              for pen,ce in zip(penalties,cemp))
            theta=np.column_stack(policies)
            sr,loss=evaluate_operator(theta,A,m)
            individual=[evaluate_operator(theta,a,v) for a,v in operators]
            if seed==SEEDS[0]:
                # Direct statewise evaluation checks the matrix shortcut at endpoints,
                # the preselected penalty, and intermediate complexity, for both T.
                idx=sorted(set([0,15,30,45,46,61,76,91]+[j for j,l in enumerate(labels) if l[-1]]))
                direct=[integrated(theta[:,idx],case,s) for s in SCRAMBLES]
                mu=(direct[0][0]+direct[1][0])/2
                sec=(direct[0][1]+direct[1][1])/2
                refsr=np.sqrt(12)*mu/np.sqrt(sec-mu**2)
                refloss=(direct[0][2]+direct[1][2])/2
                for k,j in enumerate(idx):
                    checks.append(dict(case=name,T_train=labels[j][0],lambda_reg=labels[j][1],
                        SR_operator=sr[j],SR_direct=refsr[k],loss_operator=loss[j],loss_direct=refloss[k]))
                np.testing.assert_allclose(sr[idx],refsr,rtol=2e-3,atol=2e-4)
                np.testing.assert_allclose(loss[idx],refloss,rtol=1e-2,atol=2e-5)
            np.savez_compressed(OUT/'profile_policies'/f'{name}_seed{seed}.npz',theta=theta,
                                T=np.array([l[0] for l in labels]),penalty=np.array([l[1] for l in labels]))
            for j,(n,pen,ce,cp,selected) in enumerate(labels):
                rows.append(dict(case=name,N=case['N'],rho=.5,seed=seed,T_train=n,lambda_reg=pen,
                    complexity=ce,complexity_population=cp,SR=sr[j],loss=loss[j],selected=selected,
                    SR_scramble1=individual[0][0][j],SR_scramble2=individual[1][0][j]))
            pd.DataFrame(rows).to_csv(path,index=False)
        print(f'Profiles N={case["N"]}: {time.perf_counter()-began:.1f}s',flush=True)
    pd.DataFrame(population).to_csv(OUT/'population_complexity.csv',index=False)
    if checks:pd.DataFrame(checks).to_csv(OUT/'profile_evaluation_checks.csv',index=False)
    df=pd.DataFrame(rows);summary=[]
    for (name,n),g in df.groupby(['case','T_train']):
        rng=np.random.default_rng(97144)
        weights=rng.multinomial(len(SEEDS),np.ones(len(SEEDS))/len(SEEDS),size=2000)/len(SEEDS)
        table=g.pivot(index='seed',columns='lambda_reg',values='SR').reindex(index=SEEDS)
        draws=weights@table.to_numpy()
        for j,pen in enumerate(table.columns):
            x=g[g.lambda_reg==pen]
            lo,hi=np.quantile(draws[:,j],[.025,.975])
            summary.append(dict(case=name,N=int(x.N.iloc[0]),rho=.5,T_train=n,lambda_reg=pen,
                complexity_population=x.complexity_population.iloc[0],complexity=x.complexity.mean(),
                SR=x.SR.mean(),SR_lower=lo,SR_upper=hi,selected=bool(x.selected.iloc[0]),replications=len(SEEDS)))
    pd.DataFrame(summary).to_csv(OUT/'profile_summary.csv',index=False)
    config.update(status='complete',direct_evaluation_verified=True,selected_policies_reproduced=True,
                  profile_rows=len(df),new_histories=0)
    (OUT/'profile_config.json').write_text(json.dumps(config,indent=2))
    print('Profile and population-complexity calculations complete.',flush=True)

if __name__=='__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):main()
