"""Controlli su ridge, selezione in validation e rendimenti fuori campione."""

import contextlib
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import main_moving_window as main
import nn as networks
from kernels import kernel_procedure, managed_returns_panel
from nn import NN_2, NN_procedure, evaluate
from ntk import NTK_TYPE, payoff_jacobian, ntk_complexity
from performance import equity, sharpe, statistics, strategy_returns


class EmpiricalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(9)
        dates = pd.date_range('1960-01-31', periods=18, freq='ME')
        index = dates.repeat(5)
        self.df = pd.DataFrame(rng.uniform(size=(len(index), 3)), index=index, columns=['a', 'b', 'c'])
        self.df['ret_exc_lead1m'] = rng.normal(0.01, 0.05, len(index))
        self.df['id'] = np.tile(np.arange(5), len(dates))
        self.train, self.validation, self.test = (self.df.iloc[:40], self.df.iloc[40:65], self.df.iloc[65:])
        self.features = ['a', 'b', 'c']
        self.grid = [0.0, 1e-30, 1e-6, 1e-3]

    def test_gradient_reference_preserves_independent_adam_fits(self):
        panel = networks._prepare_panel(self.train.ret_exc_lead1m, self.train[self.features])
        X, R, month_id, counts, _ = panel
        for cls, sizes in [(networks.NN_1, (3,)), (networks.NN_2, (3, 4))]:
            for grid in ([0., 1e-30, 1e-4, .01], [1e-6, 1e-30, .01]):
                reference = []
                for lam in grid:
                    torch.manual_seed(42)
                    expected = cls(3, *sizes, output_size=1)
                    optimizer = torch.optim.Adam(expected.parameters(), lr=.01)
                    for _ in range(10):
                        optimizer.zero_grad()
                        returns = networks._monthly_returns(expected, X, R, month_id, counts)
                        loss = ((1-returns)**2).mean() + lam*sum((p**2).sum() for p in expected.parameters())
                        loss.backward()
                        optimizer.step()
                    torch.manual_seed(42)
                    actual = cls(3, *sizes, output_size=1)
                    networks._train_panel(actual, panel, 10, .01, lam, reference)
                    for first, second in zip(expected.parameters(), actual.parameters()):
                        self.assertTrue(torch.equal(first.detach().view(torch.int32), second.detach().view(torch.int32)))
                self.assertEqual(len(reference), 10)

    def test_identical_parameters_skip_panel_passes_with_bounded_reference(self):
        panel = networks._prepare_panel(self.train.ret_exc_lead1m, self.train[self.features])
        reference = []
        for lam, expected_passes in [(0., 50), (1e-30, 0)]:
            torch.manual_seed(42)
            model = networks.NN_1(3, 3, 1)
            with patch('nn._monthly_returns', wraps=networks._monthly_returns) as passes:
                networks._train_panel(model, panel, 50, .01, lam, reference)
            self.assertEqual(passes.call_count, expected_passes)
        self.assertEqual(len(reference), 50)
        self.assertTrue(all(not t.requires_grad for entry in reference for tensors in entry for t in tensors))

    def test_parallel_fits_preserve_serial_paths_models_and_rng(self):
        configs = {'NN1': {'hidden_size': [2, 3], 'epochs': 4, 'lr': .01},
                   'NN2': {'hidden_sizes': [[2, 3], [2, 4], [3, 3], [3, 4]], 'epochs': 4, 'lr': .01}}
        with contextlib.redirect_stdout(io.StringIO()):
            with patch('nn.ThreadPoolExecutor', side_effect=lambda **kwargs: ThreadPoolExecutor(max_workers=1)):
                expected = NN_procedure(configs, self.train, self.validation, self.test, self.features, self.grid)
            expected_rng = torch.get_rng_state().clone()
            actual = NN_procedure(configs, self.train, self.validation, self.test, self.features, self.grid)
        self.assertTrue(torch.equal(torch.get_rng_state(), expected_rng))
        for name in configs:
            pd.testing.assert_frame_equal(actual[name]['path'], expected[name]['path'], check_exact=True)
            pd.testing.assert_series_equal(actual[name]['returns_test'], expected[name]['returns_test'], check_exact=True)
            self.assertEqual(actual[name]['params'], expected[name]['params'])
            for parameter, other in zip(actual[name]['model'].parameters(), expected[name]['model'].parameters()):
                self.assertTrue(torch.equal(parameter.detach().view(torch.int32), other.detach().view(torch.int32)))

    def test_parallel_validation_ties_preserve_input_lambda_order(self):
        configs = {'NN2': {'hidden_sizes': [[2, 3]], 'epochs': 0, 'lr': .01}}
        grid = [.001, 0., 1e-30]
        with contextlib.redirect_stdout(io.StringIO()):
            best = NN_procedure(configs, self.train, self.validation, self.test, self.features, grid)['NN2']
        self.assertEqual(best['path'].Q_validation.nunique(), 1)
        np.testing.assert_array_equal(best['path']['lambda'], grid)
        self.assertEqual(best['lam'], grid[0])

    def test_kernel_path_and_stock_weights(self):
        configs = {'linear': {}, 'polynomial2': {}, 'gaussian': {'M': 12}, 'matern': {'M': 12, 's': 3}}
        with contextlib.redirect_stdout(io.StringIO()):
            models = kernel_procedure(configs, self.train, self.validation, self.test, self.features, self.grid)
        for name, best in models.items():
            G = managed_returns_panel(self.train, self.features, best['feature_map'])
            T, P = G.shape
            mu = np.linalg.svd(G, compute_uv=False)**2/T
            for lam in self.grid:
                augmented = np.vstack([G, np.sqrt(T*lam)*np.eye(P)])
                theta = np.linalg.lstsq(augmented, np.r_[np.ones(T), np.zeros(P)], rcond=None)[0]
                row = best['path'].loc[best['path']['lambda'] == lam].iloc[0]
                np.testing.assert_allclose(row.Q_train, np.mean((1-G@theta)**2), atol=1e-12)
                # A lambda=0 un'interpolazione esatta ha volatilità numerica nulla.
                if np.std(G@theta, ddof=1) > 1e-8:
                    np.testing.assert_allclose(row.sharpe_train, sharpe(G@theta), rtol=1e-6, atol=1e-6)
                if lam > 0:
                    self.assertAlmostEqual(row.complexity, (mu/(mu+lam)).sum())
            self.assertEqual(best['lam'], best['path'].loc[best['path'].Q_validation.idxmin(), 'lambda'])
            np.testing.assert_allclose(best['returns_test'], managed_returns_panel(self.test, self.features, best['feature_map'])@best['theta'])
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(main, 'RESULTS_DIR', Path(folder)), contextlib.redirect_stdout(io.StringIO()):
                main.save_results(models, self.train, self.test, self.features, 1960)
            for name, best in models.items():
                k = main.portfolio_scale(best, self.train, self.features)
                train_gross = [np.abs(main.portfolio_weights(best, month, self.features, k)).sum()
                               for _, month in self.train.groupby(level=0)]
                self.assertAlmostEqual(np.mean(train_gross), 1.0)
                weights = pd.read_csv(Path(folder)/f'pesi_1960_{name}.csv', index_col=0, parse_dates=True)
                direct = (weights.weight.to_numpy()*self.test.ret_exc_lead1m.to_numpy())
                direct = pd.Series(direct, index=self.test.index).groupby(level=0).sum()
                np.testing.assert_allclose(direct, best['returns_test']/k, atol=1e-12)
                returns = pd.read_csv(Path(folder)/f'rendimenti_1960_{name}.csv', parse_dates=['date','formation_date'])
                self.assertTrue((returns.date == returns.formation_date+pd.offsets.MonthEnd(1)).all())
                np.testing.assert_allclose(returns.k, k)
                np.testing.assert_allclose(returns.target, 1/k)
                path = pd.read_csv(Path(folder)/f'profilo_1960_{name}.csv')
                np.testing.assert_allclose(path.Q_validation, best['path'].Q_validation/k**2)
                self.assertEqual(path.Q_validation.idxmin(), best['path'].Q_validation.idxmin())
                np.testing.assert_allclose(path.lambda_effective, path['lambda'])
                np.testing.assert_allclose(sharpe(direct), sharpe(best['returns_test']), atol=1e-9)
                # Confronto indipendente: ridge risolta direttamente con target 1/k.
                G = managed_returns_panel(self.train, self.features, best['feature_map'])
                T, P = G.shape
                augmented = np.vstack([G, np.sqrt(T*best['lam'])*np.eye(P)])
                theta_k = np.linalg.lstsq(augmented, np.r_[np.ones(T)/k, np.zeros(P)], rcond=None)[0]
                np.testing.assert_allclose(theta_k, best['theta']/k, atol=1e-9)

    def test_nn_path_and_no_test_selection(self):
        configs = {'NN1': {'hidden_size': [2, 3], 'epochs': 3, 'lr': .01},
                   'NN2': {'hidden_sizes': [[2, 3]], 'epochs': 3, 'lr': .01}}
        with contextlib.redirect_stdout(io.StringIO()):
            first = NN_procedure(configs, self.train, self.validation, self.test, self.features, [0.0, 1e-30, 1e-6, 1e-3])
            changed_test = self.test.copy()
            changed_test['ret_exc_lead1m'] *= -10
            second = NN_procedure(configs, self.train, self.validation, changed_test, self.features, [0.0, 1e-30, 1e-6, 1e-3])
        for name, best in first.items():
            self.assertTrue((best['path'].complexity_type == NTK_TYPE).all())
            self.assertTrue(best['path'].complexity.between(0, self.train.index.nunique()).all())
            np.testing.assert_allclose(best['path'].complexity, second[name]['path'].complexity)
            chosen = best['path'].loc[best['path'].Q_validation.idxmin()]
            self.assertEqual(best['lam'], chosen['lambda'])
            self.assertEqual(best['lam'], second[name]['lam'])
            for parameter, other in zip(best['model'].parameters(), second[name]['model'].parameters()):
                torch.testing.assert_close(parameter, other)
            _, train_returns = evaluate(self.train.ret_exc_lead1m, self.train[self.features], best['model'])
            self.assertAlmostEqual(float(sharpe(train_returns)), chosen.sharpe_train)
            np.testing.assert_allclose(sharpe(best['returns_test']), chosen.sharpe_test)

    def test_ntk_equals_linear_kernel_on_monthly_managed_returns(self):
        # Numeri di titoli diversi per mese: serve 1/N_t, non 1/(T*N).
        df = self.train.drop(self.train.index[[0]])
        df = pd.concat([df, self.train.iloc[:3]])
        X = torch.tensor(df[self.features].to_numpy(), dtype=torch.float64)
        R = torch.tensor(df.ret_exc_lead1m.to_numpy(), dtype=torch.float64)
        months = list(df.groupby(level=0, sort=True).indices.values())
        model = torch.nn.Linear(3, 1, bias=True).double()
        expected = managed_returns_panel(df, self.features, lambda Z: np.column_stack([Z, np.ones(len(Z))]))
        J = payoff_jacobian(model, X, R, months)
        np.testing.assert_allclose(J.numpy(), expected, atol=1e-14)
        K = expected @ expected.T / len(months)
        for lam in (1e-5, 1e-3, .1):
            direct = np.trace(np.linalg.solve(K + lam*np.eye(len(K)), K))
            self.assertAlmostEqual(ntk_complexity(model, X, R, months, lam), direct, places=10)
        self.assertEqual(ntk_complexity(model, X, R, months, 0), np.linalg.matrix_rank(expected))

    def test_ntk_reference_reuses_only_identical_parameters(self):
        panel = networks._prepare_panel(self.train.ret_exc_lead1m, self.train[self.features])
        X, R = panel[:2]
        months = list(self.train.groupby(level=0, sort=True).indices.values())
        torch.manual_seed(42)
        model = networks.NN_2(3, 3, 4, 1)
        reference = []
        for lam in [0., 1e-30, 1e-6, .001]:
            expected = ntk_complexity(model, X, R, months, lam)
            model.train()
            with patch('ntk.payoff_jacobian', wraps=payoff_jacobian) as calls:
                actual = ntk_complexity(model, X, R, months, lam, reference)
            self.assertEqual(actual, expected)
            self.assertEqual(calls.call_count, int(lam == 0))
            self.assertFalse(model.training)
        self.assertEqual(len(reference), 1)
        self.assertTrue(all(not p.requires_grad for p in reference[0][0]))
        with torch.no_grad():
            model.fc1.weight.add_(.5)
        expected = ntk_complexity(model, X, R, months, .001)
        with patch('ntk.payoff_jacobian', wraps=payoff_jacobian) as calls:
            actual = ntk_complexity(model, X, R, months, .001, reference)
        self.assertEqual(actual, expected)
        self.assertEqual(calls.call_count, 1)
        self.assertEqual(len(reference), 1)

    def test_ntk_reference_preserves_full_candidate_paths(self):
        configs = {'NN1': {'hidden_size': [2, 3], 'epochs': 3, 'lr': .01},
                   'NN2': {'hidden_sizes': [[2, 3], [3, 3]], 'epochs': 3, 'lr': .01}}
        def uncached(model, X, R, months, lam, reference):
            return ntk_complexity(model, X, R, months, lam)
        with contextlib.redirect_stdout(io.StringIO()):
            with patch('nn.ntk_complexity', side_effect=uncached):
                expected = NN_procedure(configs, self.train, self.validation, self.test, self.features, self.grid)
            actual = NN_procedure(configs, self.train, self.validation, self.test, self.features, self.grid)
        for name in configs:
            pd.testing.assert_frame_equal(actual[name]['path'], expected[name]['path'], check_exact=True)
            self.assertEqual(actual[name]['params'], expected[name]['params'])
            for parameter, other in zip(actual[name]['model'].parameters(), expected[name]['model'].parameters()):
                self.assertTrue(torch.equal(parameter.detach().view(torch.int32), other.detach().view(torch.int32)))

    def test_zero_and_tiny_lambda_use_same_numerical_rank(self):
        frames = []
        for original in (self.train, self.validation, self.test):
            frame = original.copy()
            frame['b'], frame['c'] = 2*frame.a, -frame.a
            frames.append(frame)
        train, validation, test = frames
        grid = [0.0, 1e-30, 1e-20]
        with contextlib.redirect_stdout(io.StringIO()):
            best = kernel_procedure({'linear': {}}, train, validation, test, self.features, grid)['linear']
        G = managed_returns_panel(train, self.features, lambda X: X)
        expected = np.linalg.lstsq(G, np.ones(len(G)), rcond=None)[0]
        np.testing.assert_allclose(best['theta'], expected, atol=1e-9)
        np.testing.assert_allclose(best['path'].complexity, 1, atol=1e-10)
        model = torch.nn.Linear(3, 1, bias=False).double()
        X = torch.tensor(train[self.features].to_numpy(), dtype=torch.float64)
        R = torch.tensor(train.ret_exc_lead1m.to_numpy(), dtype=torch.float64)
        months = list(train.groupby(level=0).indices.values())
        for lam in grid:
            self.assertAlmostEqual(ntk_complexity(model, X, R, months, lam), 1.0)
            self.assertEqual(ntk_complexity(model, X, torch.zeros_like(R), months, lam), 0.0)

    def test_nn_portfolio_scale_and_effective_ntk_penalty(self):
        configs = {'NN1': {'hidden_size': [2], 'epochs': 3, 'lr': .01},
                   'NN2': {'hidden_sizes': [[2, 3]], 'epochs': 3, 'lr': .01}}
        with contextlib.redirect_stdout(io.StringIO()):
            models = NN_procedure(configs, self.train, self.validation, self.test, self.features, [1e-6, 1e-3])
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(main, 'RESULTS_DIR', Path(folder)), contextlib.redirect_stdout(io.StringIO()):
                main.save_results(models, self.train, self.test, self.features, 1960)
            for name, best in models.items():
                k = main.portfolio_scale(best, self.train, self.features)
                train_gross = [np.abs(main.portfolio_weights(best, month, self.features, k)).sum()
                               for _, month in self.train.groupby(level=0)]
                self.assertAlmostEqual(np.mean(train_gross), 1.0)
                # k è unico: non viene imposta esposizione unitaria mese per mese.
                self.assertGreater(np.std(train_gross), 1e-5)
                weights = pd.read_csv(Path(folder)/f'pesi_1960_{name}.csv')
                direct = pd.Series(weights.weight.to_numpy()*self.test.ret_exc_lead1m.to_numpy(),
                                   index=self.test.index).groupby(level=0).sum()
                returns = pd.read_csv(Path(folder)/f'rendimenti_1960_{name}.csv')
                np.testing.assert_allclose(direct, returns.portfolio_return, rtol=1e-5, atol=1e-8)
                np.testing.assert_allclose(returns.portfolio_return, best['returns_test']/k, rtol=1e-6)
                np.testing.assert_allclose(sharpe(returns.portfolio_return), sharpe(best['returns_test']), rtol=1e-6)
                path = pd.read_csv(Path(folder)/f'profilo_1960_{name}.csv')
                np.testing.assert_allclose(path.lambda_effective, path['lambda']/k**2)
                np.testing.assert_allclose(path.Q_test, best['path'].Q_test/k**2)
                self.assertEqual(path.Q_validation.idxmin(), best['path'].Q_validation.idxmin())

                class ScaledModel(torch.nn.Module):
                    def __init__(self, model, scale):
                        super().__init__()
                        self.model, self.scale = model, scale

                    def forward(self, X):
                        return self.model(X)/self.scale

                X = torch.tensor(self.train[self.features].to_numpy(dtype='float32'))
                R = torch.tensor(self.train.ret_exc_lead1m.to_numpy(dtype='float32'))
                months = list(self.train.groupby(level=0).indices.values())
                scaled = ScaledModel(best['model'], k)
                C = ntk_complexity(scaled, X, R, months, best['lam']/k**2)
                selected = path.loc[path.Q_validation.idxmin()]
                self.assertAlmostEqual(C, selected.complexity, places=5)

    def test_statistics_uses_scaled_target_in_each_month(self):
        returns = pd.Series([.01, -.02, .03])
        targets = pd.Series([.1, .2, .3])
        self.assertAlmostEqual(statistics(returns, targets)['Q'], ((targets-returns)**2).mean())

    def test_nonlinear_payoff_jacobian_matches_finite_differences(self):
        torch.manual_seed(10)
        model = NN_2(3, 2, 2, 1).double()
        X = torch.tensor(self.train[self.features].to_numpy(), dtype=torch.float64)
        R = torch.tensor(self.train.ret_exc_lead1m.to_numpy(), dtype=torch.float64)
        months = list(self.train.groupby(level=0, sort=True).indices.values())
        before = [p.detach().clone() for p in model.parameters()]
        for p in model.parameters():
            p.grad = torch.ones_like(p)
        actual = payoff_jacobian(model, X, R, months).numpy()
        self.assertGreater(np.linalg.norm(actual[:, :-1]), 1e-8)
        numerical = []
        step = 1e-6
        with torch.no_grad():
            for parameter in model.parameters():
                for position in range(parameter.numel()):
                    parameter.view(-1)[position] += step
                    plus = np.array([(model(X[idx]).squeeze(-1)*R[idx]).mean().item() for idx in months])
                    parameter.view(-1)[position] -= 2*step
                    minus = np.array([(model(X[idx]).squeeze(-1)*R[idx]).mean().item() for idx in months])
                    parameter.view(-1)[position] += step
                    numerical.append((plus-minus)/(2*step))
        np.testing.assert_allclose(actual, np.stack(numerical, axis=1), atol=1e-9, rtol=1e-6)
        for parameter, saved in zip(model.parameters(), before):
            torch.testing.assert_close(parameter, saved)
            torch.testing.assert_close(parameter.grad, torch.ones_like(parameter))

    def test_nn_checkpoint_resumes_without_training_again(self):
        configs = {'NN1': {'hidden_size': [2, 3], 'epochs': 2, 'lr': .01}}
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            first = NN_procedure(configs, self.train, self.validation, self.test, self.features,
                                 [1e-6, 1e-3], checkpoint_dir=folder)['NN1']
            with patch('nn._train_panel', side_effect=AssertionError('Training ripetuto')):
                resumed = NN_procedure(configs, self.train, self.validation, self.test, self.features,
                                       [1e-6, 1e-3], checkpoint_dir=folder)['NN1']
            pd.testing.assert_frame_equal(first['path'], resumed['path'])
            np.testing.assert_array_equal(first['returns_test'], resumed['returns_test'])
            with self.assertRaisesRegex(ValueError, 'Checkpoint incompatibile'):
                NN_procedure(configs, self.train, self.validation, self.test, self.features,
                             [1e-4], checkpoint_dir=folder)

    def test_nn_two_explicit_architectures_resume_without_crossing_layers(self):
        configs = {'NN2': {'hidden_sizes': [[2, 3], [3, 4]], 'epochs': 2, 'lr': .01}}
        grid = [1e-6, 1e-3]
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            first = NN_procedure(configs, self.train, self.validation, self.test,
                                 self.features, grid, checkpoint_dir=folder)['NN2']
            self.assertEqual(first['path'].hidden_sizes.tolist(), ['[2, 3]']*2 + ['[3, 4]']*2)
            np.testing.assert_array_equal(first['path']['lambda'], grid*2)
            with patch('nn._train_panel', side_effect=AssertionError('Training ripetuto')):
                resumed = NN_procedure(configs, self.train, self.validation, self.test,
                                       self.features, grid, checkpoint_dir=folder)['NN2']
            pd.testing.assert_frame_equal(first['path'], resumed['path'], check_exact=True)
            pd.testing.assert_series_equal(first['returns_test'], resumed['returns_test'], check_exact=True)

    def test_partial_nn_checkpoint_preserves_completed_candidates(self):
        from nn import _train_panel
        configs = {'NN1': {'hidden_size': [2], 'epochs': 2, 'lr': .01}}
        grid = np.geomspace(1e-7, 1e-2, 27)
        def interrupted(*args):
            # Il punto interrotto è deterministico anche con due fit concorrenti.
            if args[4] == grid[25]:
                raise RuntimeError('Interruzione simulata')
            return _train_panel(*args)

        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            with patch('nn._train_panel', side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, 'Interruzione simulata'):
                    NN_procedure(configs, self.train, self.validation, self.test, self.features,
                                 grid, checkpoint_dir=folder)
            saved = torch.load(Path(folder)/'NN1.pt', weights_only=True)
            self.assertEqual(len(saved['path']), 25)
            with patch('nn._train_panel', wraps=_train_panel) as resumed_training:
                resumed = NN_procedure(configs, self.train, self.validation, self.test, self.features,
                                       grid, checkpoint_dir=folder)['NN1']
                self.assertEqual(resumed_training.call_count, 2)
            complete = NN_procedure(configs, self.train, self.validation, self.test, self.features, grid)['NN1']
            pd.testing.assert_frame_equal(resumed['path'], complete['path'])
            np.testing.assert_array_equal(resumed['returns_test'], complete['returns_test'])

    def test_overlapping_windows_metrics_and_bankruptcy(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for model in ['linear', 'NN1']:
                for window, value in [(1960, .01), (1961, .02)]:
                    dates = pd.date_range('1975-02-28', periods=3, freq='ME')
                    pd.DataFrame({'date': dates, 'formation_date': dates-pd.offsets.MonthEnd(1),
                                  'model': model, 'window': window, 'portfolio_return': value,
                                  'lambda_opt': .001, 'gross_exposure': 1., 'net_exposure': 0.}).to_csv(folder/f'rendimenti_{window}_{model}.csv', index=False)
            # Un CSV riassuntivo non deve essere riletto come finestra di test.
            (folder/'rendimenti_strategie.csv').write_text('non è un input\n')
            # Un refit completato solo dal kernel non deve anticipare quello della NN.
            partial = pd.read_csv(folder/'rendimenti_1961_linear.csv', parse_dates=['date', 'formation_date'])
            partial['window'] = 1962
            partial['date'] += pd.offsets.MonthEnd(2)
            partial['formation_date'] += pd.offsets.MonthEnd(2)
            partial['portfolio_return'] = .99
            partial.to_csv(folder/'rendimenti_1962_linear.csv', index=False)
            _, latest, returns = strategy_returns(folder)
            self.assertEqual(len(returns), 3)
            self.assertTrue((latest.window == 1961).all())
            self.assertTrue((returns == .02).all().all())
            np.testing.assert_allclose(equity(returns), np.array([[1.02], [1.02**2], [1.02**3]])*np.ones((3,2)))
        r = pd.Series([-.1, .2, -1.1, .5])
        np.testing.assert_allclose(equity(r), [.9, 1.08, 0, 0])
        self.assertEqual(statistics(r)['max_drawdown_excess'], -1)
        self.assertEqual(statistics(r)['cagr_excess'], -1)
        self.assertTrue(np.isnan(sharpe([0, 0])))


if __name__ == '__main__':
    unittest.main()
