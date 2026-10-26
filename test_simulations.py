"""Controlli economici e numerici del DGP e della rappresentazione periodica."""

import contextlib
import io
import tempfile
import unittest
import sqlite3
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import simulations as sim
from kernels import (
    fit_W, get_weights, managed_returns, periodic_sobolev_features,
)
from simulation_numerics import periodic_managed_returns, fit_ridge, loading_table, conditional_policy_moments


class PortfolioDGPTests(unittest.TestCase):
    def test_fourier_series_matches_direct_definition(self):
        z = np.linspace(0, 1, 51)
        expected = sum(
            np.cos(2*np.pi*m*z)/(m**3.5*np.log(m+1))
            for m in range(1, 1001)
        )
        np.testing.assert_allclose(sim.psi(z, 1000), expected, atol=1e-12)

    def test_conditional_optimum_for_all_economies(self):
        rng = np.random.default_rng(42)
        for N in (10, 300, 600, 1200):
            Z = sim.Z_process(8, N, 3, np.array([0, 0.5, 0.95]), rng)
            R, mu, B = sim.returns(Z, sim.delta, sim.a, 1.0, 32, rng=rng)
            self.assertEqual(R.shape, (8, N))
            self.assertTrue(np.all((B >= 0.5) & (B <= 1.5)))
            self.assertLess(sim.check_E4(B, mu), 1e-12)
            lambda_t, variance = sim.factor_moments(B)
            w = B/N
            np.testing.assert_allclose(np.sum(w*mu, axis=1), 0.5, atol=1e-12)
            portfolio_variance = (
                variance*np.sum(w*B, axis=1)**2 + np.sum(w**2, axis=1)
            )
            np.testing.assert_allclose(portfolio_variance, 0.25, atol=1e-12)
            np.testing.assert_allclose(
                1 - 4*np.mean(B**2, axis=1)
                * (variance*np.mean(B**2, axis=1) + 1/N),
                0, atol=1e-12,
            )
            np.testing.assert_allclose(mu, lambda_t[:, None]*B)
            np.testing.assert_allclose(
                sim.true_weights(Z, sim.delta, sim.a, 32), w,
            )

    def test_exact_rademacher_distribution_has_claimed_moments(self):
        # Tutti gli stati degli undici shock indipendenti, senza errore Monte Carlo.
        B = np.linspace(0.5, 1.5, 10)[None, :]
        lambda_t, variance = sim.factor_moments(B)
        shocks = np.asarray(list(product((-1, 1), repeat=11)))
        R = (
            B*(lambda_t + np.sqrt(variance)*shocks[:, :1])
            + shocks[:, 1:]
        )
        mu = lambda_t*B[0]
        second_moment = R.T @ R/len(R)
        np.testing.assert_allclose(R.mean(axis=0), mu, atol=1e-12)
        np.testing.assert_allclose(second_moment @ (B[0]/10), mu, atol=1e-12)
        payoff = R @ (B[0]/10)
        self.assertAlmostEqual(payoff.mean(), 0.5)
        self.assertAlmostEqual(payoff.var(), 0.25)
        self.assertAlmostEqual(np.mean((1-payoff)**2), 0.5)
        self.assertAlmostEqual(np.sqrt(12)*payoff.mean()/payoff.std(), np.sqrt(12))

    def test_inadmissible_variance_is_rejected(self):
        with self.assertRaises(ValueError):
            sim.factor_moments(np.full((1, 9), 1.5))

    def test_small_simulation_writes_consistent_outputs(self):
        with tempfile.TemporaryDirectory() as folder:
            with contextlib.redirect_stdout(io.StringIO()):
                df, summary = sim.run_simulations(
                    N_values=[10, 600], rho_values=[0.5], trials=2,
                    TRAIN_SIZES=np.array([5, 10]), M=16, M_features=17,
                    output_dir=folder,
                )
            self.assertEqual(len(df), 8)
            self.assertEqual(len(summary), 4)
            self.assertTrue(np.isfinite(df.select_dtypes(include=np.number)).all().all())
            self.assertTrue((df["Q_star"] == 0.5).all())
            self.assertTrue((df["regret"] >= 0).all())
            self.assertTrue((df["complexity"] > 0).all())
            self.assertTrue((df["complexity"] <= df["T_train"]).all())
            np.testing.assert_allclose(df["SR_gap"], df["SR_star"]-df["SR_hat"])
            np.testing.assert_allclose(summary["SR_gap_mean"], summary["SR_star"]-summary["SR_mean"])
            self.assertTrue((summary["b"] == 2).all())
            np.testing.assert_allclose(
                df["lambda_reg"], df["T_train"]**(-2/3),
            )
            self.assertEqual(len(pd.read_csv(Path(folder)/"Q_trials.csv")), 8)
            self.assertEqual(len(pd.read_csv(Path(folder)/"Q_summary.csv")), 4)
            self.assertEqual(len(pd.read_csv(Path(folder)/"Q_vs_N.csv")), 4)
            self.assertEqual(len(pd.read_csv(Path(folder)/"Q_vs_rho.csv")), 2)


class PeriodicKernelTests(unittest.TestCase):
    def test_ridge_complexity_uses_uncentered_second_moment(self):
        # G ha secondo momento diag(2, 1/2), senza sottrarre la media.
        G = np.diag([2.0, 1.0])
        theta, complexity = fit_W(G, 0.5, return_complexity=True)
        expected = np.linalg.solve(G.T @ G + np.eye(2), G.T @ np.ones(2))
        np.testing.assert_allclose(theta, expected)
        self.assertAlmostEqual(complexity, 2/2.5 + 0.5/1.0)
        # A penalita' nulla la complexity e' il rango, anche con colonne dipendenti.
        G = np.ones((3, 5))
        theta, complexity = fit_W(G, 0, return_complexity=True)
        self.assertEqual(complexity, 1)
        np.testing.assert_allclose(G @ theta, 1)

    def test_periodic_kernel_and_constant_direction(self):
        features = periodic_sobolev_features(3, M=7)
        Z = np.array([[0.1, 0.2, 0.3], [0.4, 0.7, 0.9]])
        mapped = features(Z)
        np.testing.assert_allclose(mapped, features(Z + [1, -2, 3]), atol=1e-12)
        np.testing.assert_array_equal(mapped[:, 0], 1)
        expected = 1 + 0.25*np.cos(2*np.pi*(Z[0]-Z[1])).sum()
        self.assertAlmostEqual(mapped[0] @ mapped[1], expected)
        self.assertEqual(periodic_sobolev_features(3, M=1000)(Z).shape, (2, 999))

    def test_kernel_contains_interactions(self):
        features = periodic_sobolev_features(3, M=65)
        Z = np.array([[0, 0, 0], [0.2, 0, 0], [0, 0.3, 0], [0.2, 0.3, 0]])
        mapped = features(Z)
        self.assertGreater(np.linalg.norm(mapped[0]-mapped[1]-mapped[2]+mapped[3]), 0.01)

    def test_managed_returns_equal_direct_portfolio_payoffs(self):
        rng = np.random.default_rng(7)
        Z = rng.uniform(size=(4, 11, 3))
        R = rng.normal(size=(4, 11))
        features = periodic_sobolev_features(3, M=31)
        theta = rng.normal(size=31)
        G = managed_returns(Z, R, features, batch_size=4)
        direct = np.array([
            get_weights(Z[t], theta, features, batch_size=3) @ R[t]
            for t in range(4)
        ])
        np.testing.assert_allclose(G @ theta, direct, atol=1e-12)


class AcceleratedSimulationTests(unittest.TestCase):
    def test_conditional_evaluation_matches_exhaustive_shocks(self):
        rng = np.random.default_rng(714)
        Z = rng.uniform(size=(3,10,3))
        B = sim.betas(Z,sim.delta,sim.a,32)
        features = periodic_sobolev_features(3,M=17)
        coefficients = rng.normal(size=(17,2))*.1
        shift,risk = conditional_policy_moments(Z,B,features.frequencies,features.scales,coefficients,1.)
        shocks = np.asarray(list(product((-1,1),repeat=11)))
        for t in range(3):
            premium,variance = sim.factor_moments(B[t:t+1])
            R = B[t]*(premium+np.sqrt(variance)*shocks[:,:1])+shocks[:,1:]
            difference = features(Z[t])@coefficients/10-B[t,:,None]/10
            payoffs = R@difference
            np.testing.assert_allclose(shift[t],payoffs.mean(axis=0),atol=1e-12)
            np.testing.assert_allclose(risk[t],(payoffs*payoffs).mean(axis=0),atol=1e-12)

    def test_block_history_preserves_prefix_and_original_dgp(self):
        features = periodic_sobolev_features(3,M=17)
        rng = np.random.default_rng(42)
        Z = sim.Z_process(20,10,3,.5,rng)
        R,_,_ = sim.returns(Z,sim.delta,sim.a,1.,32,rng=rng)
        expected = managed_returns(Z,R,features)
        short = sim._training_history(20,10,.5,0,42,32,features,block_size=20)
        extended = sim._training_history(40,10,.5,0,42,32,features,block_size=20)
        np.testing.assert_allclose(short,expected,atol=1e-12)
        np.testing.assert_array_equal(short,extended[:20])

    def test_added_horizons_preserve_saved_estimates_and_resume(self):
        options = dict(N_values=[10, 12], rho_values=[0.5], trials=2,
                       M=16, M_features=17, threads=2, max_replications=3)
        old_times = np.array([5, 20])
        new_times = np.array([5, 10, 15, 20])
        original = sim._simulate_trial
        calls = []
        def interrupt(*args):
            calls.append(tuple(args[8]))
            self.assertEqual(args[0], 20)
            self.assertEqual(tuple(args[8]), (10, 15))
            if len(calls) == 2:
                raise RuntimeError("interruzione estensione")
            return original(*args)
        with tempfile.TemporaryDirectory() as folder, tempfile.TemporaryDirectory() as clean:
            with contextlib.redirect_stdout(io.StringIO()):
                previous, _ = sim.run_simulations(output_dir=folder, TRAIN_SIZES=old_times, **options)
                with patch.object(sim, "_simulate_trial", side_effect=interrupt):
                    with self.assertRaisesRegex(RuntimeError, "interruzione estensione"):
                        sim.run_simulations(output_dir=folder, TRAIN_SIZES=new_times, **options)
                with patch.object(sim, "_simulate_trial", wraps=original) as work:
                    extended, _ = sim.run_simulations(output_dir=folder, TRAIN_SIZES=new_times, **options)
                    self.assertEqual(work.call_count, 2)
                    self.assertTrue(all(tuple(call.args[8]) == (10, 15) for call in work.call_args_list))
                expected, _ = sim.run_simulations(output_dir=clean, TRAIN_SIZES=new_times, **options)
            retained = extended[extended.T_train.isin(previous.T_train)].reset_index(drop=True)
            pd.testing.assert_frame_equal(retained, previous)
            pd.testing.assert_frame_equal(extended, expected)

    def test_total_replication_limit_preserves_the_grid(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            options = dict(N_values=[10, 12], rho_values=[0, 0.5], trials=3,
                           TRAIN_SIZES=np.array([5, 10]), M=16, M_features=17,
                           max_replications=5, output_dir=folder, threads=2)
            df, summary = sim.run_simulations(**options)
            self.assertEqual(len(df), 10)
            self.assertEqual(len(summary), 8)
            self.assertTrue((summary["trials"] == summary["trials_target"]).all())
            self.assertEqual(set(zip(df["N"], df["rho"])), {(10, 0), (10, 0.5), (12, 0), (12, 0.5)})
            with patch.object(sim, "_simulate_trial", side_effect=AssertionError("replica ripetuta")):
                repeated, _ = sim.run_simulations(**options)
            pd.testing.assert_frame_equal(df, repeated)

    def test_tabulated_series_keeps_every_harmonic(self):
        rng = np.random.default_rng(17)
        Z = rng.uniform(size=(3, 11, 7))
        Z.ravel()[:4] = [0, 1, np.nextafter(0., 1.), np.nextafter(1., 0.)]
        for M in (1, 2, 8, 9, 16, 32, 1000):
            expected = sum(np.cos(2*np.pi*m*Z)/(m**3.5*np.log(m+1)) for m in range(1, M+1))
            np.testing.assert_allclose(sim.psi(Z, M), expected, rtol=1e-12, atol=1e-12)

    def test_loading_interpolation_bound_and_dense_grid(self):
        rng = np.random.default_rng(901)
        z = np.r_[np.linspace(0, 1, 10001), rng.uniform(size=100000)]
        table, bound = loading_table(1000, 3)
        self.assertLessEqual(bound, 1e-16)
        self.assertGreater(len(table), 2*1000)
        m = np.arange(1, 1001, dtype=float)
        coefficients = np.r_[0., 1/(m**3.5*np.log(m+1))]
        expected = np.polynomial.chebyshev.chebval(np.cos(2*np.pi*z), coefficients)
        np.testing.assert_allclose(sim.psi(z, 1000), expected, rtol=0, atol=5e-15)
        np.testing.assert_allclose(sim.psi(z+1, 1000), sim.psi(z, 1000), atol=5e-15)
        self.assertTrue(np.isnan(sim.psi(np.array([np.nan, np.inf]), 1000)).all())

    def test_all_999_managed_features_match_direct_evaluation(self):
        from numba import set_num_threads
        rng = np.random.default_rng(18)
        Z = rng.uniform(size=(7, 19, 3))
        Z[0, :4] = [[0, 0, 0], [1, 1, 1], [0, 1, 0], [1, 0, 1]]
        R = rng.normal(size=Z.shape[:2])
        features = periodic_sobolev_features(3, M=1000)
        expected = managed_returns(Z, R, features, batch_size=4)
        set_num_threads(1)
        actual = periodic_managed_returns(Z, R, features.frequencies, features.scales)
        set_num_threads(2)
        parallel = periodic_managed_returns(Z, R, features.frequencies, features.scales)
        np.testing.assert_array_equal(actual, parallel)
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)

    def test_symmetric_ridge_matches_svd_and_linear_system(self):
        rng = np.random.default_rng(19)
        for shape in ((5, 12), (12, 5), (8, 8)):
            G = rng.normal(size=shape)*np.geomspace(1, 1e-3, shape[1])
            G[:, -1] = G[:, 0]
            for lam in (0.007, 0.05, 0.5):
                expected, expected_C = fit_W(G, lam, return_complexity=True)
                actual, actual_C = fit_ridge(G, lam)
                direct = np.linalg.solve(G.T@G+shape[0]*lam*np.eye(shape[1]), G.sum(axis=0))
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)
                np.testing.assert_allclose(actual, direct, rtol=1e-10, atol=1e-12)
                self.assertAlmostEqual(actual_C, expected_C, places=11)

    def test_whole_trial_matches_original_training_and_population_moments(self):
        rng = np.random.default_rng(42)
        Z = sim.Z_process(20,10,3,.5,rng)
        R,_,_ = sim.returns(Z,sim.delta,sim.a,1.,1000,rng=rng)
        features = periodic_sobolev_features(3,M=1000)
        G = managed_returns(Z,R,features)
        theta, complexity = fit_W(G,20**(-2/3),return_complexity=True)
        original = sim.evaluate_population
        captured = []
        def evaluate(coefficients, benchmark, sigma_eps):
            captured.append(coefficients.copy())
            return original(coefficients,benchmark,sigma_eps)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()), patch.object(sim,"evaluate_population",side_effect=evaluate):
            df,_ = sim.run_simulations(N_values=[10],rho_values=[.5],trials=1,
                TRAIN_SIZES=np.array([20]),M=1000,M_features=1000,output_dir=folder,threads=2)
        np.testing.assert_allclose(captured[0][:,0],theta,rtol=1e-10,atol=1e-12)
        self.assertAlmostEqual(df.complexity.iloc[0],complexity,places=10)
        self.assertTrue((df.SR_gap >= -1e-10).all())
        np.testing.assert_allclose(df.Q_hat-df.Q_star,df.regret,atol=1e-12)

    def test_interrupted_run_resumes_without_repeating_saved_trials(self):
        options = dict(N_values=[10, 12], rho_values=[0.5], trials=2,
            TRAIN_SIZES=np.array([5, 10]), M=16, M_features=17, threads=2)
        original = sim._simulate_trial
        calls = []
        def interrupt(*args):
            calls.append(1)
            if len(calls) == 2:
                raise RuntimeError("interruzione di prova")
            return original(*args)
        with tempfile.TemporaryDirectory() as resumed, tempfile.TemporaryDirectory() as clean:
            with contextlib.redirect_stdout(io.StringIO()), patch.object(sim, "_simulate_trial", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interruzione"):
                    sim.run_simulations(output_dir=resumed, **options)
            with contextlib.closing(sqlite3.connect(Path(resumed)/"checkpoints.sqlite3")) as saved:
                self.assertEqual(saved.execute("SELECT COUNT(*) FROM trials").fetchone()[0], 1)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(sim, "_simulate_trial", wraps=original) as work:
                actual, actual_summary = sim.run_simulations(output_dir=resumed, **options)
                self.assertEqual(work.call_count, 3)
            with contextlib.redirect_stdout(io.StringIO()):
                expected, expected_summary = sim.run_simulations(output_dir=clean, **options)
            pd.testing.assert_frame_equal(actual, expected)
            pd.testing.assert_frame_equal(actual_summary, expected_summary)
            with contextlib.redirect_stdout(io.StringIO()), patch.object(sim, "_simulate_trial", side_effect=AssertionError("replica ripetuta")):
                again, _ = sim.run_simulations(output_dir=resumed, **options)
            pd.testing.assert_frame_equal(again, expected)
            with self.assertRaisesRegex(ValueError, "parametri diversi"):
                sim.run_simulations(output_dir=resumed, **(options | {"trials": 3}))


if __name__ == "__main__":
    unittest.main()
