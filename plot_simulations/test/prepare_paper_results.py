"""Statistiche e audit del run di test; i quattro plot leggono solo questi CSV.

Bootstrap delle storie intere: preserva dipendenza tra orizzonti e lambda.
Le bande sono intervalli Monte Carlo puntuali al 95%, condizionati ai lambda
calibrati. Non sono bande simultanee ne' intervalli sullo Sharpe di mercato.
"""

import hashlib
import json

import numpy as np
import pandas as pd

from experiment_common import OUT, ROOT, ECONOMIES, SIZES, FINAL_SEEDS, PROFILE_T

OUT=ROOT/'results_simulations/test_kernel_alignment'


def bootstrap_curves(group, x, metrics, rng):
    seeds = sorted(group.seed.unique())
    weights = rng.multinomial(len(seeds), np.ones(len(seeds))/len(seeds), size=4000)/len(seeds)
    output, sampled = {}, {}
    for source, name in metrics.items():
        table = group.pivot(index="seed", columns=x, values=source).sort_index().sort_index(axis=1)
        assert not table.isna().any().any()
        values = table.to_numpy()
        draws = weights @ values
        sampled[name] = draws
        output[name] = values.mean(axis=0)
        output[name + "_lower"], output[name + "_upper"] = np.quantile(draws,[.025,.975],axis=0)
    output[x] = table.columns.to_numpy()
    output["trials"] = len(seeds)
    return pd.DataFrame(output), sampled


def main():
    status = json.loads((OUT / "run_status.json").read_text())
    if status["status"] != "complete":
        raise RuntimeError("Il run finale deve essere completo prima dell'analisi da paper.")
    data = pd.read_csv(OUT / "Q_trials.csv", float_precision="round_trip")
    assert len(data) == 160 * len(SIZES)
    assert set(data.seed) == set(FINAL_SEEDS)
    assert data.groupby(["N","rho"]).seed.nunique().eq(32).all()
    plan=json.loads((OUT/'config.json').read_text())
    assert set(zip(data.N,data.rho)) == {tuple(e) for e in plan['economies']}
    assert data.groupby(["N","rho","seed"]).T_train.nunique().eq(len(SIZES)).all()
    np.testing.assert_allclose(data['b'],2,atol=0,rtol=0)
    np.testing.assert_allclose(data.lambda_reg,
                               data.lambda_multiplier*data.T_train**(-2/3),rtol=1e-14)
    np.testing.assert_allclose(data.Q_hat,.5+data.regret,atol=2e-15,rtol=0)
    assert data.SR_hat.max() <= np.sqrt(12)+1e-12
    assert data.regret.min() >= 0
    data['direction_gap'] = 1/(1+data.SR_hat**2/12)-.5
    data['scale_gap'] = data.Q_hat-1/(1+data.SR_hat**2/12)
    assert data.direction_gap.min() > 0 and data.scale_gap.min() >= -1e-12
    np.testing.assert_allclose(data.direction_gap+data.scale_gap,data.regret,atol=2e-15,rtol=0)
    rng = np.random.default_rng(512302)
    summaries, rates, sensitivities = [], [], []
    for (N,rho), group in data.groupby(["N","rho"]):
        summary, draws = bootstrap_curves(group,"T_train",dict(
            SR_hat="SR",complexity="complexity",direction_gap="Q_direction",regret="regret",
            SR_gap="SR_gap"),rng)
        for name in ["SR","complexity","regret","SR_gap"]:
            summary.rename(columns={name:name+"_mean"},inplace=True)
        summary.rename(columns={"Q_direction":"Q_direction_gap"},inplace=True)
        summary['N'], summary['rho'] = N,rho
        summary['b'],summary['SR_star'],summary['Q_star'] = 2,np.sqrt(12),.5
        summary['trials_target'] = 32
        population = group.groupby('T_train').complexity_population.first()
        summary['complexity_population'] = summary.T_train.map(population)
        summaries.append(summary)
        mask = summary.T_train >= 5000
        x = np.log(summary.loc[mask,'T_train'].to_numpy())
        centered = x-x.mean()
        for name, expected in [('regret',-2/3),('Q_direction',-2/3),('SR_gap',-2/3),('complexity',1/3)]:
            boot_slopes = np.log(draws[name][:,mask]) @ centered / (centered @ centered)
            col = name+'_mean' if name != 'Q_direction' else 'Q_direction_gap'
            logged = np.log(summary.loc[mask,col].to_numpy())
            slope = logged @ centered / (centered @ centered)
            fitted = logged.mean()+slope*centered
            lower,upper = np.quantile(boot_slopes,[.025,.975])
            rates.append(dict(N=N,rho=rho,metric=name,slope=slope,lower=lower,upper=upper,
                reference_exponent=expected,T_min=5000,T_max=int(SIZES[-1]),points=int(mask.sum()),
                R_squared=1-np.sum((logged-fitted)**2)/np.sum((logged-logged.mean())**2)))
        population_slope = np.polyfit(x,np.log(summary.loc[mask,'complexity_population']),1)[0]
        rates.append(dict(N=N,rho=rho,metric='complexity_population',slope=population_slope,
            lower=np.nan,upper=np.nan,reference_exponent=1/3,T_min=5000,T_max=int(SIZES[-1]),
            points=int(mask.sum()),R_squared=np.nan))
        # Finestre dichiarate per transitorio, figure e archivio completo.
        windows=[(20,200),(200,2200),(1000,10000),(1500,10000),(5000,10000),
                 (200,54000),(675,54000),(1500,54000),(3300,54000),
                 (5000,54000),(11000,54000)]
        for start,end in windows:
            subset=summary.T_train.between(start,end)
            time=np.log(summary.loc[subset,'T_train'].to_numpy())
            centered_time=time-time.mean()
            for metric,col in [('SR_gap','SR_gap_mean'),('regret','regret_mean'),
                               ('Q_direction','Q_direction_gap')]:
                boot=np.log(draws[metric][:,subset])@centered_time/(centered_time@centered_time)
                slope=np.log(summary.loc[subset,col].to_numpy())@centered_time/(centered_time@centered_time)
                lower,upper=np.quantile(boot,[.025,.975])
                sensitivities.append(dict(N=N,rho=rho,metric=metric,T_min=start,T_max=end,
                    points=int(subset.sum()),slope=slope,lower=lower,upper=upper))
    pd.concat(summaries,ignore_index=True).to_csv(OUT / "paper_summary.csv",index=False)
    pd.DataFrame(rates).to_csv(OUT / "paper_rates.csv",index=False)
    pd.DataFrame(sensitivities).to_csv(OUT/'rate_window_sensitivity.csv',index=False)
    # Livello del riferimento per il gap Sharpe: stessi piloti, nessun fit sui risultati finali.
    pilots=pd.concat([pd.read_csv(OUT/'pilot_results.csv'),pd.read_csv(OUT/'N15_pilot_results.csv')],ignore_index=True)
    references=pd.read_csv(OUT/'rate_reference.csv')
    for index,row in references.iterrows():
        selected=pilots[(pilots.N==row.N)&np.isclose(pilots.ell,row.ell)&np.isclose(pilots.c,row.c)].copy()
        selected['SR_gap']=np.sqrt(12)-selected.SR_validation
        means=selected.groupby('T_train').SR_gap.mean()
        assert len(means)==4 and (means>0).all()
        references.loc[index,'A_SR']=np.exp(np.mean(np.log(means)+2/3*np.log(means.index)))
        loss=selected.groupby('T_train').regret.mean()
        references.loc[index,'A_loss']=np.exp(np.mean(np.log(loss)+2/3*np.log(loss.index)))
    references.to_csv(OUT/'rate_reference.csv',index=False)
    profiles = pd.read_csv(OUT / "lambda_profiles_by_economy.csv",float_precision="round_trip")
    assert profiles.T_train.eq(PROFILE_T).all()
    assert profiles.groupby(["N","rho","lambda_reg"]).seed.nunique().eq(32).all()
    all_profiles = []
    for (N,rho),group in profiles.groupby(['N','rho']):
        frame,_ = bootstrap_curves(group,'lambda_reg',dict(SR_population='SR',complexity='complexity'),rng)
        frame.rename(columns={'SR':'SR_mean','complexity':'complexity_mean'},inplace=True)
        frame['N'],frame['rho'],frame['T_train'] = N,rho,PROFILE_T
        all_profiles.append(frame)
    pd.concat(all_profiles,ignore_index=True).to_csv(OUT / "paper_profiles.csv",index=False)
    hashes=json.loads((OUT / "protected_hashes.json").read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in hashes.items())
    (OUT / "statistics_verification.tmp.json").write_text(json.dumps(dict(status='passed',
        histories=160,calibration_histories=16,points=len(data),bootstrap_draws=4000,
        bootstrap_unit='whole simulated history',interval='pointwise percentile 95%',
        b=2,rate_window=[5000,int(SIZES[-1])],rate_window_fixed_before_final_seeds=True,
        production_files_unchanged=True,lambda_selection='integrated validation loss on independent pilot histories only',
        interpretation='Finite-window slopes are diagnostics; the theorem gives stochastic upper rates, not equality for every DGP.'),indent=2))
    (OUT/'statistics_verification.tmp.json').replace(OUT/'statistics_verification.json')
    print(pd.DataFrame(rates).to_string(index=False))


if __name__ == '__main__':
    main()
