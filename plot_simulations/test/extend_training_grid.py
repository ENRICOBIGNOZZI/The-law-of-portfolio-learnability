"""Completa gli orizzonti mancanti sulle stesse storie, senza ricalibrare.

Rigenera blocchi interi di 8.000 osservazioni per conservare il prefisso RNG.
Salva ogni storia nel checkpoint; non modifica risultati o policy già presenti.
"""

import hashlib
import json
import sqlite3
import time

import numpy as np
import pandas as pd
from numba import set_num_threads
from threadpoolctl import threadpool_limits

from experiment_common import (OUT, ROOT, ECONOMIES, SIZES, FINAL_SEEDS,
    PROFILE_T, PROFILE_LAMBDA, POWER, FEATURES, sim, population_benchmark,
    evaluate_population)
from aligned_experiment import configuration, export
from calibrate_kernel import scaling
from paper_numerics import ridge_from_moments
from simulation_numerics import periodic_managed_returns, fit_ridge


def main():
    config = configuration(pd.read_csv(OUT/'choices.csv'))
    ell = config['ell']; ratio = scaling(ell)
    db = sqlite3.connect(OUT/'checkpoints.sqlite3')
    population = {}; started = time.perf_counter(); completed = 0
    for trial, seed in enumerate(FINAL_SEEDS, 1):
        for N, rho in ECONOMIES:
            old_rows, old_profiles = db.execute(
                'SELECT rows,profiles FROM final WHERE N=? AND rho=? AND seed=?',
                (N, rho, seed)).fetchone()
            rows = json.loads(old_rows); profiles = json.loads(old_profiles)
            missing = sorted(set(map(int, SIZES)) - {r['T_train'] for r in rows})
            need_profile = any(r['T_train'] != PROFILE_T for r in profiles)
            completed += 1
            if not missing and not need_profile:
                continue
            multiplier = config['multipliers'][N]*ell**(-6)
            cache = OUT/'policies'/f'N{N}_rho{rho:g}_seed{seed}.npz'
            with np.load(cache) as saved:
                old_sizes = saved['T_train'].copy()
                old_coefficients = saved['coefficients'][:, :len(old_sizes)].copy()
                profile_coefficients = saved['coefficients'][:, len(old_sizes):].copy()
                profile_penalties = saved['profile_lambda'].copy()
            check_T = 11000 if max(missing or [PROFILE_T]) > 8000 else 200
            length = max([check_T, *missing, PROFILE_T if need_profile else 0])
            length = ((length+7999)//8000)*8000
            G = sim._training_history(length, N, rho, 0, seed, sim.M, FEATURES)
            if trial == 1:
                reference = old_coefficients[:, int(np.flatnonzero(old_sizes == check_T)[0])]
                theta, _ = fit_ridge(G[:check_T]*ratio, multiplier*check_T**(-2/3))
                np.testing.assert_allclose(theta*ratio, reference, rtol=2e-5, atol=2e-7)
            policies = []; complexities = []
            for n in missing:
                penalty = multiplier*n**(-2/3)
                if n < len(ratio):
                    theta, c = fit_ridge(G[:n]*ratio, penalty)
                    theta *= ratio
                    if trial == 1:
                        ref, cref = ridge_from_moments(G[:n].T@G[:n]/n,
                            G[:n].mean(axis=0), penalty/ratio**2)
                        np.testing.assert_allclose(theta, ref, rtol=2e-5, atol=2e-7)
                        np.testing.assert_allclose(c, cref, rtol=2e-6, atol=2e-6)
                else:
                    theta, c = ridge_from_moments(G[:n].T@G[:n]/n,
                        G[:n].mean(axis=0), penalty/ratio**2)
                policies.append(theta); complexities.append(c)
            if need_profile:
                baseline_penalty = multiplier*PROFILE_T**(-2/3)
                profile_penalties = np.sort(np.r_[PROFILE_LAMBDA*ell**(-6), baseline_penalty])
                moment = G[:PROFILE_T].T@G[:PROFILE_T]/PROFILE_T
                mean = G[:PROFILE_T].mean(axis=0)
                candidates = [ridge_from_moments(moment, mean, lam/ratio**2)
                              for lam in profile_penalties]
                profile_coefficients = np.column_stack([v[0] for v in candidates])
            del G
            benchmark = population_benchmark(N, sim.delta, tuple(sim.a), sim.M,
                sim.s, 1000, 1., power=POWER, scramble_seed=83091)
            if missing:
                coefficients = np.column_stack(policies)
                values = evaluate_population(coefficients, benchmark)
                if N not in population:
                    Z, B, freq, scales, _ = benchmark
                    squared = np.sum(B*B, axis=1)
                    exposure = periodic_managed_returns(Z, B, freq, scales)
                    weighted = exposure*np.sqrt((N*N/(2*squared*squared)-1/squared)[:, None])
                    moment = weighted.T@weighted/len(Z)
                    moment.flat[::len(moment)+1] += np.r_[1., scales**2/2, scales**2/2]/N
                    population[N] = {n: ridge_from_moments(moment, np.zeros(len(ratio)),
                        multiplier*n**(-2/3)/ratio**2)[1] for n in missing}
                additions = []
                for j, n in enumerate(missing):
                    row = rows[0].copy()
                    row.update(T_train=n, lambda_reg=multiplier*n**(-2/3),
                        Q_hat=float(values['Q_hat'][j]), regret=float(values['regret'][j]),
                        SR_hat=float(values['SR_hat'][j]), SR_gap=float(values['SR_gap'][j]),
                        complexity=complexities[j], complexity_population=population[N][n])
                    additions.append(row)
                updated = sorted(rows+additions, key=lambda r: r['T_train'])
                assert [r for r in updated if r['T_train'] not in missing] == rows
            else:
                updated = rows
            if need_profile:
                values = evaluate_population(profile_coefficients, benchmark)
                profiles = [dict(N=N, rho=rho, seed=seed, T_train=PROFILE_T,
                    lambda_reg=float(lam), complexity=candidates[j][1],
                    SR_population=float(values['SR_hat'][j]), Q_population=float(values['Q_hat'][j]),
                    SR_star=sim.SR_ann, baseline=bool(lam == baseline_penalty))
                    for j, lam in enumerate(profile_penalties)]
            by_size = dict(zip(old_sizes, old_coefficients.T))
            by_size.update(zip(missing, policies))
            combined = np.column_stack([*(by_size[n] for n in SIZES), *profile_coefficients.T])
            temporary = cache.with_suffix('.tmp.npz')
            np.savez_compressed(temporary, coefficients=combined, T_train=SIZES,
                                profile_lambda=profile_penalties)
            temporary.replace(cache)
            db.execute('UPDATE final SET rows=?,profiles=? WHERE N=? AND rho=? AND seed=?',
                       (json.dumps(updated), json.dumps(profiles), N, rho, seed))
            db.commit()
            (OUT/'extension_status.json').write_text(json.dumps(dict(status='running',
                completed=completed, total=160, training_sizes=SIZES.tolist())))
            if completed == 1 or completed % 10 == 0:
                print(f'Orizzonti aggiunti {missing}: {completed}/160; '
                      f'{time.perf_counter()-started:.1f}s', flush=True)
    db.execute('UPDATE metadata SET config=?', (json.dumps(config, sort_keys=True),))
    db.commit()
    (OUT/'config.json').write_text(json.dumps(config, indent=2))
    export(db)
    hashes = json.loads((OUT/'protected_hashes.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest() == sha for p, sha in hashes.items())
    (OUT/'extension_status.tmp.json').write_text(json.dumps(dict(status='complete', completed=160,
        total=160, training_sizes=SIZES.tolist(), same_seeds=True, old_policy_rows_preserved=True,
        full_rng_blocks=True, numerical_solver_cross_checked=True), indent=2))
    (OUT/'extension_status.tmp.json').replace(OUT/'extension_status.json')
    db.close()
    print('COMPLETE: orizzonti aggiunti, parametri e risultati precedenti conservati.', flush=True)


if __name__ == '__main__':
    set_num_threads(4)
    with threadpool_limits(limits=4):
        main()
