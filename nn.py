from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from math import isfinite
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from performance import sharpe
from ntk import NTK_TYPE, ntk_complexity


class NN_1(nn.Module):#approssima W

    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()

        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class NN_2(nn.Module):#approssima W
    def __init__(self, input_size, hidden_size1, hidden_size2, output_size):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size1)
        self.fc2 = nn.Linear(hidden_size1, hidden_size2)
        self.fc3 = nn.Linear(hidden_size2, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x



def _prepare_panel(returns, characteristics):
    X = torch.from_numpy(characteristics.to_numpy(dtype="float32"))
    R = torch.tensor(returns.to_numpy(dtype="float32"), dtype=torch.float32).reshape(-1)
    codes, dates = pd.factorize(characteristics.index, sort=True)
    month_id = torch.tensor(codes, dtype=torch.long)
    counts = torch.bincount(month_id).to(dtype=X.dtype)
    return X, R, month_id, counts, pd.DatetimeIndex(dates).rename(None)


def _monthly_returns(model, X, R, month_id, counts):
    output = model(X).squeeze(-1)
    totals = torch.zeros_like(counts).index_add(0, month_id, output * R)
    return totals / counts


def train(returns, characteristics, epochs, lr, NN, lam=0.0):
    panel = _prepare_panel(returns, characteristics)
    return _train_panel(NN, panel, epochs, lr, lam)


def _train_panel(model, panel, epochs, lr, lam, reference=None):
    """Adam; reference contiene gradienti dello stesso pannello e architettura."""
    if not isfinite(lam) or lam < 0:
        raise ValueError("lam deve essere finito e non negativo.")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    X, R, month_id, counts, _ = panel
    parameters = tuple(model.parameters())
    record = reference is not None and not reference

    model.train()

    for epoch in range(epochs):
        optimizer.zero_grad()

        previous = reference[epoch] if reference is not None and epoch < len(reference) else None
        if previous is not None and all(torch.equal(p, before) for p, before in zip(parameters, previous[0])):
            for parameter, gradient in zip(parameters, previous[1]):
                parameter.grad = gradient.clone()
        else:
            portfolio_returns = _monthly_returns(model, X, R, month_id, counts)
            ((1 - portfolio_returns) ** 2).mean().backward()
            if record:
                reference.append((
                    tuple(p.detach().clone() for p in parameters),
                    tuple(p.grad.detach().clone() for p in parameters),
                ))
        # La penalità e tutti i passi Adam restano specifici del singolo lambda.
        penalty = lam * sum((p ** 2).sum() for p in parameters)
        penalty.backward()
        optimizer.step()

    return model

@torch.no_grad()
def evaluate(returns, characteristics, NN):
    return _evaluate_panel(NN, _prepare_panel(returns, characteristics))


@torch.no_grad()
def _evaluate_panel(model, panel):
    model.eval()
    X, R, month_id, counts, dates = panel
    portfolio_returns = _monthly_returns(model, X, R, month_id, counts)

    Q = ((1 - portfolio_returns) ** 2).mean().item()

    returns_series = pd.Series(
        portfolio_returns.numpy(),
        index=pd.DatetimeIndex(dates),
        name="portfolio_return",
    )

    return Q, returns_series

def NN_procedure(
    configurations, df_train, df_validation, df_test, characteristics, lambda_reg,
    checkpoint_dir=None,
):
    lambda_reg = tuple(lambda_reg)
    if not lambda_reg or any(not isfinite(lam) or lam < 0 for lam in lambda_reg):
        raise ValueError("Servono valori di lambda finiti e non negativi.")

    D = len(characteristics)
    # Converte ogni pannello una sola volta, riutilizzandolo per tutti i candidati.
    train_panel, validation_panel, test_panel = [
        _prepare_panel(df["ret_exc_lead1m"], df[characteristics])
        for df in (df_train, df_validation, df_test)
    ]
    months = list(df_train.groupby(level=0, sort=True).indices.values())

    best_models = {}

    for model_name, options in configurations.items():
        if model_name == "NN1":
            model_class = NN_1
            candidates = [(h,) for h in options["hidden_size"]]

        elif model_name == "NN2":
            model_class = NN_2
            candidates = [tuple(sizes) for sizes in options["hidden_sizes"]]
        else:
            raise ValueError(f"Architettura sconosciuta: {model_name}")
        best_Q = float("inf")
        best_lam = None
        best_model = None
        best_params = None
        path = []
        checkpoint = Path(checkpoint_dir) / f"{model_name}.pt" if checkpoint_dir is not None else None
        configuration = {
            "features": list(characteristics), "options": options,
            "lambda_grid": [float(lam) for lam in lambda_reg],
            "train_rows": len(df_train), "train_start": str(df_train.index.min()),
            "train_end": str(df_train.index.max()), "complexity": NTK_TYPE,
        }
        if checkpoint is not None and checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["configuration"] != configuration:
                raise ValueError(f"Checkpoint incompatibile: {checkpoint}")
            path, best_Q, best_params = saved["path"], saved["best_Q"], saved["best_params"]
            if best_params is not None:
                best_model = model_class(D, *best_params["hidden_sizes"], output_size=1)
                best_model.load_state_dict(saved["model"])
                best_lam = best_params["lam"]
            print(f"{model_name}: ripresa da {len(path)} candidati salvati.", flush=True)
        completed = {(row["hidden_sizes"], row["lambda"]) for row in path}

        for hidden_sizes in candidates:
            print(
                f"{model_name}: hidden_sizes={hidden_sizes}, "
                f"{len(lambda_reg)} valori di lambda", flush=True,
            )
            jobs = []
            for lam in lambda_reg:
                if (str(list(hidden_sizes)), float(lam)) in completed:
                    continue
                # Inizializza le reti in sequenza: nessun RNG nei thread.
                torch.manual_seed(options.get("seed", 42))
                jobs.append((lam, model_class(D, *hidden_sizes, output_size=1)))
            if not jobs:
                continue

            reference, ntk_reference = [], []

            def fit(job):
                lam, model = job
                model = _train_panel(
                    model, train_panel, options["epochs"], options["lr"], lam, reference,
                )
                Q_train, train_returns = _evaluate_panel(model, train_panel)
                Q_validation, validation_returns = _evaluate_panel(model, validation_panel)
                candidate_Q_test, candidate_returns = _evaluate_panel(model, test_panel)
                complexity = ntk_complexity(model, train_panel[0], train_panel[1], months, lam, ntk_reference)
                row = {
                    "hidden_sizes": str(list(hidden_sizes)),
                    "lambda": float(lam),
                    "complexity": complexity,
                    "complexity_type": NTK_TYPE,
                    "seed": options.get("seed", 42),
                    "epochs": options["epochs"],
                    "lr": options["lr"],
                    "Q_train": Q_train,
                    "Q_validation": Q_validation,
                    "Q_test": candidate_Q_test,
                    "sharpe_train": float(sharpe(train_returns)),
                    "sharpe_validation": float(sharpe(validation_returns)),
                    "sharpe_test": float(sharpe(candidate_returns)),
                }
                return row, model

            # Il primo fit prepara i riferimenti, poi condivisi in sola lettura.
            first = fit(jobs[0])
            with ThreadPoolExecutor(max_workers=2) as executor:
                # map restituisce i risultati nell'ordine originale dei lambda.
                for row, model in chain([first], executor.map(fit, jobs[1:])):
                    path.append(row)
                    if row["Q_validation"] < best_Q:
                        best_Q = row["Q_validation"]
                        best_lam = row["lambda"]
                        best_model = model
                        best_params = {
                            "hidden_sizes": hidden_sizes,
                            "epochs": options["epochs"],
                            "lr": options["lr"],
                            "lam": best_lam,
                        }
                    if checkpoint is not None and len(path) % 25 == 0:
                        _save_checkpoint(checkpoint, configuration, path, best_Q, best_params, best_model)
                        print(f"{model_name}: {len(path)} candidati con NTK salvati.", flush=True)

        if best_model is None:
            raise ValueError(f"Nessun modello valido per {model_name}")
        if checkpoint is not None:
            _save_checkpoint(checkpoint, configuration, path, best_Q, best_params, best_model)


        Q_test, returns_test = _evaluate_panel(best_model, test_panel)
        sharpe_test = float(sharpe(returns_test))

        best_models[model_name] = {
            "model": best_model,
            "params": best_params,
            "lam": best_lam,
            "Q_validation": best_Q,
            "Q_test": Q_test,
            "sharpe_test": sharpe_test,
            "returns_test": returns_test.rename(model_name),
            "path": pd.DataFrame(path),
        }

        print(
            f"{model_name}: hidden_sizes={best_params['hidden_sizes']}, "
            f"lambda={best_lam:.3e}, "
            f"Q_validation={best_Q:.6f}, Q_test={Q_test:.6f}, "
            f"Sharpe_test={sharpe_test:.6f}", flush=True,
        )
    return best_models


def _save_checkpoint(file, configuration, path, best_Q, best_params, model):
    file.parent.mkdir(parents=True, exist_ok=True)
    temporary = file.with_suffix(".tmp")
    torch.save({
        "configuration": configuration, "path": path, "best_Q": best_Q,
        "best_params": best_params, "model": model.state_dict() if model is not None else None,
    }, temporary)
    temporary.replace(file)
