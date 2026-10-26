from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from empirical_config import (
    START_YEAR, END_YEAR, TRAIN_YEARS, VALIDATION_YEARS, TEST_YEARS,
    LAMBDA_GRID, NN_CONFIGURATIONS, RESULTS_DIR,
)
from kernels import get_weights, kernel_procedure
from manage_data import load_data, ranked_data
from nn import NN_procedure
from ntk import NTK_TYPE


def portfolio_weights(best, month, characteristics, k):
    X = month[characteristics].to_numpy(dtype=float)
    if "theta" in best:
        return get_weights(X, best["theta"], best["feature_map"]) / k
    best["model"].eval()
    with torch.no_grad():
        output = best["model"](torch.tensor(X, dtype=torch.float32))
    return output.squeeze(-1).numpy().astype(float) / (len(month) * k)


def portfolio_scale(best, df_train, characteristics):
    """Un solo k: esposizione lorda media del vincitore sul train, prima della scala."""
    gross = [
        np.abs(portfolio_weights(best, month, characteristics, k=1.0)).sum()
        for _, month in df_train.groupby(level=0, sort=True)
    ]
    k = float(np.mean(gross))
    if not np.isfinite(k) or k <= 0:
        raise ValueError("Impossibile calibrare k: esposizione train nulla o non finita.")
    return k


def save_results(models, df_train, df_test, characteristics, year):
    """Allena g a target 1; esporta W=g/k e la loss Q_k, con target 1/k.

    Lo stesso k vale per tutti i candidati della famiglia/finestra: Q_k=Q_1/k²,
    quindi la scelta in validation non cambia. Per la NN parametrizzata come
    W_theta=g_theta/k, anche la penalità sui parametri e il lambda del NTK
    diventano lambda/k². Il rapporto spettrale e la complessità restano uguali.
    Per i kernel theta_k=theta_1/k e il lambda RKHS resta quello originale.
    """
    for name, best in models.items():
        k = portfolio_scale(best, df_train, characteristics)
        path = best["path"].copy()
        path[["Q_train", "Q_validation", "Q_test"]] /= k ** 2
        path["k"] = k
        path["target"] = 1 / k
        path["lambda_effective"] = path["lambda"] / k ** 2 if "model" in best else path["lambda"]
        path.to_csv(RESULTS_DIR / f"profilo_{year}_{name}.csv", index=False)
        weights = []
        for date, month in df_test.groupby(level=0, sort=True):
            output = month[["id"]].copy()
            output["weight"] = portfolio_weights(best, month, characteristics, k)
            weights.append(output)

        weights = pd.concat(weights)
        weights.to_csv(RESULTS_DIR / f"pesi_{year}_{name}.csv", index_label="formation_date")
        returns = (best["returns_test"].astype(float) / k).rename("portfolio_return").to_frame()
        returns.index.name = "formation_date"
        returns["date"] = returns.index + pd.offsets.MonthEnd(1)
        returns["model"] = name
        returns["window"] = year
        returns["lambda_opt"] = best["lam"]
        returns["k"] = k
        returns["target"] = 1 / k
        returns["gross_exposure_train"] = 1.0
        selected = path.loc[path["Q_validation"].idxmin()]
        returns["lambda_effective_opt"] = selected["lambda_effective"]
        returns["complexity_opt"] = selected["complexity"]
        returns["complexity_type"] = NTK_TYPE if "model" in best else "managed_features"
        returns["gross_exposure"] = weights["weight"].abs().groupby(level=0).sum()
        returns["net_exposure"] = weights["weight"].groupby(level=0).sum()
        file = RESULTS_DIR / f"rendimenti_{year}_{name}.csv"
        returns.to_csv(file.with_suffix(".tmp"))
        file.with_suffix(".tmp").replace(file)
        print(
            f"{year} {name}: k={k:.6g}, gross train=1, "
            f"gross test medio={returns['gross_exposure'].mean():.4f}; "
            "profilo, pesi e rendimenti salvati.", flush=True,
        )


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "start_year": START_YEAR, "end_year": END_YEAR,
        "train_years": TRAIN_YEARS, "validation_years": VALIDATION_YEARS,
        "test_years": TEST_YEARS, "lambda_grid": LAMBDA_GRID.tolist(),
        "nn": NN_CONFIGURATIONS,
        "nn_complexity": NTK_TYPE,
        "portfolio_scaling": "selected_train_mean_gross_one",
    }
    config_file = RESULTS_DIR / "config.json"
    if config_file.exists():
        saved = json.loads(config_file.read_text())
        if any(saved.get(key) != value for key, value in config.items()):
            raise ValueError("Configurazione diversa dai risultati salvati: eliminare i risultati prima del nuovo run.")
    else:
        config_file.write_text(json.dumps(config, indent=2) + "\n")
    torch.set_num_threads(4)
    window_years = TRAIN_YEARS + VALIDATION_YEARS + TEST_YEARS
    for year in range(START_YEAR, END_YEAR - window_years + 2):
        checkpoint = RESULTS_DIR / f"completato_{year}.txt"
        if checkpoint.exists():
            continue
        print(f"\nFINESTRA {year}: {len(LAMBDA_GRID)} valori di lambda, incluso 0", flush=True)
        frames = []
        for data_year in range(year, year + window_years):
            tmp, characteristics = load_data(YEAR=data_year)
            tmp = tmp.dropna(subset=["ret_exc_lead1m"]).copy()
            frames.append(ranked_data(tmp, characteristics))
        df = pd.concat(frames)
        del frames
        train_end = year + TRAIN_YEARS
        validation_end = train_end + VALIDATION_YEARS
        df_train = df.loc[df.index.year < train_end]
        df_validation = df.loc[(df.index.year >= train_end) & (df.index.year < validation_end)]
        df_test = df.loc[df.index.year >= validation_end]
        del df

        kernels = {"linear": {}, "polynomial2": {}, "gaussian": {},
                   "matern": {"s": len(characteristics) / 2 + 1.5}}
        kernels = {name: options for name, options in kernels.items()
                   if not (RESULTS_DIR / f"rendimenti_{year}_{name}.csv").exists()}
        models = kernel_procedure(
            kernels, df_train, df_validation, df_test, characteristics, LAMBDA_GRID,
        )
        save_results(models, df_train, df_test, characteristics, year)
        del models
        for name, options in NN_CONFIGURATIONS.items():
            if (RESULTS_DIR / f"rendimenti_{year}_{name}.csv").exists():
                continue
            models = NN_procedure(
                {name: options}, df_train, df_validation, df_test,
                characteristics, LAMBDA_GRID,
                checkpoint_dir=RESULTS_DIR / "checkpoints" / str(year),
            )
            save_results(models, df_train, df_test, characteristics, year)
        # Ogni grafico resta in uno script autonomo; aggiorna solo questa finestra.
        for module in ("plots_empirics.plot_sharpe_complexity", "plots_empirics.plot_sharpe_in_sample"):
            subprocess.run([sys.executable, "-B", "-m", module, str(year)], cwd=Path(__file__).parent, check=True)
        for module in ("plots_empirics.plot_equity", "strategy_statistics"):
            subprocess.run([sys.executable, "-B", "-m", module], cwd=Path(__file__).parent, check=True)
        checkpoint.write_text("Sei strategie e grafici completati.\n")
        print(f"Finestra {year} completata.", flush=True)


if __name__ == "__main__":
    main()
