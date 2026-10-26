"""DGP a un fattore con discriminante nullo, k=1 e sigma_eps=1.

Esecuzione (200 repliche totali): python simulations.py (CSV in results_simulations/)
Prova ridotta:       python simulations.py --smoke
Grafici separati:    python "plots_empirics/Plot simulations.py"

Ogni replica viene salvata in SQLite. La riesecuzione riprende quelle mancanti.
I CSV vengono aggiornati dopo ogni giro delle combinazioni N e rho.
Lo Sharpe integra esattamente gli shock, poi usa 1024 stati Sobol indipendenti
dal training per integrare le caratteristiche. Non e' uno Sharpe campionario.

La rappresentazione Sobolev e la serie dei loading sono troncamenti finiti;
il numero di feature del kernel e' distinto dal numero di armoniche del DGP.
"""

import argparse
from collections import Counter
import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import ndtr
from numba import get_num_threads, set_num_threads

from kernels import periodic_sobolev_features
from simulation_numerics import fourier_series, periodic_managed_returns, fit_ridge
from population_evaluation import population_benchmark, evaluate_population


def Z_process(T, N, D, rho, rng=None):
    if T <= 0 or N <= 0 or D <= 0:
        raise ValueError("T, N e D devono essere positivi.")
    rho = np.asarray(rho, dtype=float)
    if rho.shape not in ((), (D,)) or not np.isfinite(rho).all() or np.any(np.abs(rho) >= 1):
        raise ValueError("rho deve essere scalare o avere D elementi, tutti in (-1, 1).")
    rng = np.random if rng is None else rng
    S = np.empty((T, N, D))
    S[0] = rng.normal(size=(N, D))
    for t in range(1, T):
        S[t] = rho*S[t-1] + np.sqrt(1-rho**2)*rng.normal(size=(N, D))
    # La CDF standard applicata sul posto evita copie grandi quanto tutto Z.
    return ndtr(S, out=S)


def psi(z, M, s=3):
    return fourier_series(z, M, s)


def betas(Z, delta, a, M, s=3):
    Z = np.asarray(Z, dtype=float)
    a = np.asarray(a, dtype=float)
    if a.shape != (Z.shape[-1],):
        raise ValueError("a deve contenere un coefficiente per caratteristica.")
    return 1 + delta*np.sum(a*psi(Z, M, s), axis=-1)


def factor_moments(B, sigma_eps=1.0):
    """Premio e varianza condizionale del fattore, con k=1 e discriminante zero."""
    B = np.asarray(B, dtype=float)
    if B.ndim != 2 or min(B.shape) == 0 or not np.isfinite(B).all():
        raise ValueError("B deve essere una matrice finita non vuota (T, N).")
    if not np.isfinite(sigma_eps) or sigma_eps <= 0:
        raise ValueError("sigma_eps deve essere positivo e finito.")
    if np.any(np.sum(B**2, axis=1) == 0):
        raise ValueError("I loading non possono essere tutti nulli.")

    N = B.shape[1]
    sigma_F_t_squared = (
        N**2/(4*np.sum(B**2, axis=1)**2)
        - sigma_eps**2/np.sum(B**2, axis=1)
    )
    if np.any(sigma_F_t_squared <= 0):
        raise ValueError("Varianza condizionale del fattore non positiva.")
    lambda_t = N/(2*np.sum(B**2, axis=1))
    return lambda_t, sigma_F_t_squared


def factors(B, sigma_eps=1.0, rng=None):
    rng = np.random if rng is None else rng
    lambda_t, sigma_F_t_squared = factor_moments(B, sigma_eps)
    eta = rng.choice([-1, 1], size=len(B))
    F = lambda_t + np.sqrt(sigma_F_t_squared)*eta
    return F, lambda_t


def noise(T, N, sigma_eps=1.0, rng=None):
    rng = np.random if rng is None else rng
    return sigma_eps*rng.choice([-1, 1], size=(T, N))


def returns(Z, delta, a, sigma_eps, M, s=3, rng=None):
    """Restituisce R, mu e B; conserva B per benchmark e controllo E4."""
    T, N, _ = Z.shape
    B = betas(Z, delta, a, M, s)
    F, lambda_t = factors(B, sigma_eps, rng)
    E = noise(T, N, sigma_eps, rng)
    mu = B*lambda_t[:, None]
    R = B*F[:, None] + E
    return R, mu, B


def true_weights(Z, delta, a, M, s=3):
    """Pesi effettivi beta(Z)/N per la loss con target uno."""
    return betas(Z, delta, a, M, s)/Z.shape[-2]


def check_E4(B, mu, sigma_eps=1.0):
    """Massimo errore in E_t[RR'](B/N)=mu, senza matrici N per N."""
    lambda_t, sigma_F_t_squared = factor_moments(B, sigma_eps)
    N = B.shape[1]
    residual = (
        (sigma_F_t_squared + lambda_t**2)[:, None]
        * B*np.sum(B*(B/N), axis=1)[:, None]
        + sigma_eps**2*B/N - mu
    )
    return float(np.max(np.abs(residual)))


D = 3
s = 3
b = 2*s/D
C_lambda_reg = 1.0
ell = 1.0

a = np.ones(D)
# Serie infinita: delta = 1/(6*sum_m 1/(m**(7/2)*log(m+1))).
delta = 0.107667675775347
sigma_eps = 1.0
SR_ann = np.sqrt(12)
Q_star = 0.5

N_values = [300, 600, 1200]
rho_values = [0, 0.5, 0.95]
trials = 100
TRAIN_SIZES = np.array([100, 150, 200, 300, 400, 600, 800, 1200, 1600,
                        2400, 3200, 4800, 6400, 9600, 12800])
M = 1000                 # Armoniche nella serie dei loading.
M_features = 1000        # Budget kernel: costante e coppie, quindi 999 feature.
RESULTS_DIR = Path(__file__).resolve().parent/"results_simulations"


def run_simulations(
    *, N_values=N_values, rho_values=rho_values, trials=trials,
    TRAIN_SIZES=TRAIN_SIZES, M=M, M_features=M_features,
    output_dir=RESULTS_DIR, seed=42,
    threads=None, max_replications=None,
):
    """Training cronologico; valutazione indipendente dei momenti di popolazione.

    Le lunghezze sono annidate nella stessa storia. A N fissato, lo stesso
    seed per ogni rho accoppia innovazioni gaussiane e shock dei rendimenti.
    I benchmark esatti sono SR_ann=sqrt(12) e Q_star=0.5 per ogni economia.
    """
    N_values = tuple(N_values)
    rho_values = tuple(rho_values)
    TRAIN_SIZES = np.asarray(TRAIN_SIZES)
    if not N_values or any(not isinstance(N, (int, np.integer)) or N < 10 for N in N_values):
        raise ValueError("Servono valori interi di N >= 10.")
    if not rho_values or any(not np.isfinite(rho) or abs(rho) >= 1 for rho in rho_values):
        raise ValueError("Servono valori di rho in (-1, 1).")
    if not isinstance(trials, (int, np.integer)) or trials < 1:
        raise ValueError("trials deve essere un intero positivo.")
    if max_replications is not None and (
            not isinstance(max_replications, (int, np.integer))
            or not 1 <= max_replications <= len(N_values)*len(rho_values)*trials):
        raise ValueError("max_replications deve essere un intero nella griglia prevista.")
    if (TRAIN_SIZES.ndim != 1 or len(TRAIN_SIZES) == 0
            or not np.issubdtype(TRAIN_SIZES.dtype, np.integer)
            or np.any(TRAIN_SIZES < 1)):
        raise ValueError("TRAIN_SIZES deve contenere interi positivi.")

    threads = min(8, get_num_threads()) if threads is None else threads
    set_num_threads(threads)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    T = int(np.max(TRAIN_SIZES))
    feature_map = periodic_sobolev_features(D, M=M_features, s=s, ell=ell)
    feature_count = feature_map(np.zeros((1, D))).shape[1]
    config = dict(
        numerics="conditional_population_v2", history_block_size=8000,
        evaluation="independent_scrambled_sobol_conditional_moments", evaluation_power=10,
        evaluation_seed=73091, D=D, s=s, delta=delta, a=a.tolist(),
        sigma_eps=sigma_eps, ell=ell, C_lambda_reg=C_lambda_reg,
        N_values=[int(N) for N in N_values], rho_values=[float(rho) for rho in rho_values],
        trials=int(trials), TRAIN_SIZES=TRAIN_SIZES.tolist(), M=int(M),
        M_features=int(M_features), seed=int(seed),
    )
    if max_replications is not None:
        config["max_replications"] = int(max_replications)
    schedule = [(int(N), float(rho), trial+1)
                for trial in range(trials) for N in N_values for rho in rho_values]
    if max_replications is not None:
        schedule = schedule[:max_replications]
    planned = set(schedule)
    targets = Counter((N, rho) for N, rho, trial in schedule)
    encoded_config = json.dumps(config, sort_keys=True)
    checkpoint = sqlite3.connect(output_dir/"checkpoints.sqlite3")
    try:
        checkpoint.execute("CREATE TABLE IF NOT EXISTS metadata (config TEXT NOT NULL)")
        checkpoint.execute("CREATE TABLE IF NOT EXISTS trials (N INTEGER, rho REAL, trial INTEGER, rows TEXT NOT NULL, PRIMARY KEY (N, rho, trial))")
        stored = checkpoint.execute("SELECT config FROM metadata").fetchone()
        if stored is None:
            checkpoint.execute("INSERT INTO metadata VALUES (?)", (encoded_config,))
            checkpoint.commit()
        elif stored[0] != encoded_config:
            previous = json.loads(stored[0])
            old_times = previous.pop("TRAIN_SIZES", None)
            current = dict(config)
            new_times = current.pop("TRAIN_SIZES")
            # A massimo T invariato il seed rigenera esattamente la stessa storia.
            if (old_times is None or previous != current or not set(old_times).issubset(new_times)
                    or max(old_times) != max(new_times)):
                raise ValueError("Checkpoint con parametri diversi: usa una cartella di output diversa.")
        (output_dir/"config.json").write_text(json.dumps(config, indent=2))
        results, completed, saved_horizons = [], set(), {}
        horizons = {int(n) for n in TRAIN_SIZES}
        for N, rho, trial, payload in checkpoint.execute("SELECT N, rho, trial, rows FROM trials ORDER BY trial, N, rho"):
            rows = json.loads(payload)
            if ((N, rho, trial) not in planned
                    or not rows
                    or len({row["T_train"] for row in rows}) != len(rows)
                    or not {row["T_train"] for row in rows}.issubset(horizons)
                    or any((row["N"], row["rho"], row["trial"]) != (N, rho, trial) for row in rows)):
                raise ValueError("Checkpoint incoerente con la griglia richiesta.")
            for row in rows:
                row["trials_target"] = targets[(N, rho)]
            results.extend(rows)
            saved_horizons[(N, rho, trial)] = rows
            if len(rows) == len(TRAIN_SIZES):
                completed.add((N, rho, trial))
        checkpoint.execute("UPDATE metadata SET config=?", (encoded_config,))
        checkpoint.commit()
        total = len(schedule)
        print(f"Repliche complete su {len(TRAIN_SIZES)} lunghezze: {len(completed)}/{total}; "
              f"stime gia' salvate: {len(results)}; thread: {threads}", flush=True)
        # Prima copri tutte le economie, poi aggiungi le repliche successive.
        for trial in range(trials):
            changed = False
            for N in N_values:
                for rho in rho_values:
                    key = (int(N), float(rho), trial+1)
                    if key in completed or key not in planned:
                        continue
                    start = time.perf_counter()
                    previous_rows = saved_horizons.get(key, [])
                    existing = {row["T_train"] for row in previous_rows}
                    missing = np.array([t for t in TRAIN_SIZES if t not in existing])
                    rows = _simulate_trial(
                        T, N, rho, trial, seed, M, feature_map, feature_count,
                        missing, targets[(N, rho)],
                    )
                    merged = sorted(previous_rows+rows, key=lambda row: row["T_train"])
                    checkpoint.execute("INSERT INTO trials VALUES (?, ?, ?, ?) "
                                       "ON CONFLICT(N,rho,trial) DO UPDATE SET rows=excluded.rows",
                        (*key, json.dumps(merged, default=lambda value: value.item(), allow_nan=False)))
                    checkpoint.commit()
                    results.extend(rows)
                    completed.add(key)
                    changed = True
                    print(f"{len(completed)}/{total} | N={N}, rho={rho:g}, replica={trial+1}/{targets[(N, rho)]} | {time.perf_counter()-start:.1f}s", flush=True)
            if changed:
                _save_results(results, output_dir)
        return _save_results(results, output_dir)
    finally:
        checkpoint.close()


def _training_history(T, N, rho, trial, seed, M, feature_map, block_size=8000):
    """DGP a blocchi: memoria limitata, primo blocco compatibile con la corsa precedente."""
    G = np.empty((T, 1+2*len(feature_map.frequencies)))
    state = None
    for start in range(0,T,block_size):
        length = min(block_size,T-start)
        rng = (np.random.default_rng(seed+trial) if start == 0 else
               np.random.default_rng(np.random.SeedSequence([seed+trial,17041,start//block_size])))
        S = np.empty((length,N,D))
        innovation_scale = np.sqrt(1-rho**2)
        S[0] = (rng.normal(size=(N,D)) if state is None else
                rho*state+innovation_scale*rng.normal(size=(N,D)))
        for t in range(1,length):
            S[t] = rho*S[t-1]+innovation_scale*rng.normal(size=(N,D))
        state = S[-1].copy()
        Z = ndtr(S,out=S)
        R,mu,B = returns(Z,delta,a,sigma_eps,M,s,rng)
        if trial == 0 and check_E4(B,mu,sigma_eps) > 1e-10:
            raise RuntimeError("Il DGP non supera il controllo E4.")
        G[start:start+length] = periodic_managed_returns(
            Z,R,feature_map.frequencies,feature_map.scales)
    return G


def _simulate_trial(T, N, rho, trial, seed, M, feature_map, feature_count, TRAIN_SIZES, trials):
    G = _training_history(T,N,rho,trial,seed,M,feature_map)
    policies, complexities, penalties = [], [], []
    for n in TRAIN_SIZES:
        penalty = C_lambda_reg*n**(-b/(b+1))
        theta, complexity = fit_ridge(G[:n],penalty)
        policies.append(theta)
        complexities.append(complexity)
        penalties.append(penalty)
    del G
    benchmark = population_benchmark(N,delta,tuple(a),M,s,feature_count,ell)
    values = evaluate_population(np.column_stack(policies),benchmark,sigma_eps)
    spectrum = benchmark[-1]
    rows = []
    for j,n in enumerate(TRAIN_SIZES):
        penalty = penalties[j]
        rows.append({
            "N": N, "rho": rho, "trial": trial+1, "T_train": n,
            "evaluation_states": values["population_eval_points"],
            "lambda_reg": penalty, "delta": delta, "sigma_eps": sigma_eps,
            "SR_star": SR_ann, "Q_star": Q_star, "b": b,
            "M_fourier": M, "M_features": feature_count,
            "Q_hat": values["Q_hat"][j], "regret": values["regret"][j],
            "SR_hat": values["SR_hat"][j], "SR_gap": values["SR_gap"][j],
            "complexity": complexities[j],
            "complexity_population": float(np.sum(spectrum/(spectrum+penalty))),
            "trials_target": int(trials),
        })
    return rows


def _save_results(results, output_dir):
    df = pd.DataFrame(results).sort_values(["N", "rho", "trial", "T_train"]).reset_index(drop=True)
    summary = df.groupby(
        ["N", "rho", "T_train"], as_index=False,
    ).agg(
        lambda_reg=("lambda_reg", "first"),
        evaluation_states=("evaluation_states", "first"),
        complexity_population=("complexity_population", "first"),
        Q_star=("Q_star", "first"), SR_star=("SR_star", "first"),
        b=("b", "first"),
        M_fourier=("M_fourier", "first"), M_features=("M_features", "first"),
        Q_mean=("Q_hat", "mean"), Q_std=("Q_hat", "std"),
        regret_mean=("regret", "mean"), regret_std=("regret", "std"),
        SR_mean=("SR_hat", "mean"), SR_std=("SR_hat", "std"),
        complexity_mean=("complexity", "mean"), complexity_std=("complexity", "std"),
        SR_gap_mean=("SR_gap", "mean"), SR_gap_std=("SR_gap", "std"),
        trials=("trial", "count"),
        trials_target=("trials_target", "first"),
    )
    for metric in ("Q", "regret", "SR", "complexity", "SR_gap"):
        summary[f"{metric}_se"] = summary[f"{metric}_std"]/np.sqrt(summary["trials"])

    for name, frame in (
        ("Q_trials.csv", df), ("Q_summary.csv", summary),
        ("Q_vs_N.csv", summary[summary["rho"] == 0.5]),
        ("Q_vs_rho.csv", summary[summary["N"] == 600]),
    ):
        temporary = output_dir/(name+".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(output_dir/name)
    return df, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Esegue una simulazione ridotta.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--max-replications", type=int, default=200,
                        help="Limite totale di repliche, distribuite a turni su N e rho.")
    args = parser.parse_args()
    if args.smoke:
        run_simulations(
            N_values=[10, 600], rho_values=[0, 0.5, 0.95], trials=2,
            TRAIN_SIZES=np.array([12, 24]), M=32, M_features=65,
            output_dir=args.output_dir or RESULTS_DIR/"preview", threads=args.threads,
        )
    else:
        run_simulations(output_dir=args.output_dir or RESULTS_DIR, threads=args.threads,
                        max_replications=args.max_replications)


if __name__ == "__main__":
    main()
