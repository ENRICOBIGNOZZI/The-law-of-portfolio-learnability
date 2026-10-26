"""Configurazione condivisa dell'esperimento corrente, senza dipendenze da run precedenti."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import simulations as sim
from kernels import periodic_sobolev_features
from population_evaluation import population_benchmark, evaluate_population

OUT = ROOT / "results_simulations/test_kernel_alignment"
ECONOMIES = [(10, .5), (30, 0.), (30, .5), (30, .95), (15, .5)]
SIZES = np.array([20, 50, 100, 150, 200, 300, 450, 675, 1000, 1500, 2200, 3300, 5000, 7500,
                  10000, 11000, 16000, 24000, 36000, 54000])
PROFILE_LAMBDA = np.logspace(-7, 0, 25)
PROFILE_T = 10000
FINAL_SEEDS = list(range(30042, 30074))
POWER = 11
# Le policy salvate usano queste coordinate; ell selezionato entra nella penalty.
FEATURES = periodic_sobolev_features(sim.D, M=sim.M_features, s=sim.s, ell=1.)


def base_config():
    return dict(scope="isolated test, paper experiment", economies=ECONOMIES,
        TRAIN_SIZES=SIZES.tolist(), D=sim.D, s=sim.s, b=sim.b, delta=sim.delta,
        a=sim.a.tolist(), M_fourier=sim.M, M_features=999,
        sigma_eps=sim.sigma_eps, final_seeds=FINAL_SEEDS,
        evaluation_power=POWER, evaluation_seed=83091,
        evaluation="independent scrambled Sobol conditional population moments",
        profile_T=PROFILE_T, rate_fit_T_min=5000, N_reference=30, rho_reference=.5)
