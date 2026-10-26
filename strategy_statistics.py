"""Statistiche per strategia: periodo OOS comune e singole finestre di test."""

import pandas as pd

from empirical_config import RESULTS_DIR
from performance import statistics, strategy_returns


def main(results_dir=RESULTS_DIR):
    panel, latest, returns = strategy_returns(results_dir)
    rows = []
    for model in returns:
        exposures = latest.loc[(latest["model"] == model) & latest["date"].isin(returns.index)]
        rows.append({
            "model": model, "start": returns.index.min(), "end": returns.index.max(),
            **statistics(returns[model], exposures.set_index("date")["target"].reindex(returns.index)),
            "mean_gross_exposure": exposures["gross_exposure"].mean(),
            "mean_net_exposure": exposures["net_exposure"].mean(),
            "mean_complexity": exposures["complexity_opt"].mean(),
            "complexity_type": exposures["complexity_type"].iloc[0],
        })
    summary = pd.DataFrame(rows)
    summary.to_csv(results_dir / "statistiche_strategie.csv", index=False)
    rows = []
    for (model, window), group in panel.groupby(["model", "window"]):
        group = group.sort_values("date")
        rows.append({
            "model": model, "window": window, "lambda_opt": group["lambda_opt"].iloc[0],
            "lambda_effective_opt": group["lambda_effective_opt"].iloc[0],
            "k": group["k"].iloc[0], "target": group["target"].iloc[0],
            "gross_exposure_train": group["gross_exposure_train"].iloc[0],
            "complexity_opt": group["complexity_opt"].iloc[0],
            "complexity_type": group["complexity_type"].iloc[0],
            "start": group["date"].min(), "end": group["date"].max(),
            **statistics(group["portfolio_return"], group["target"]),
            "mean_gross_exposure": group["gross_exposure"].mean(),
            "mean_net_exposure": group["net_exposure"].mean(),
        })
    pd.DataFrame(rows).to_csv(results_dir / "statistiche_finestre.csv", index=False)
    returns.to_csv(results_dir / "rendimenti_strategie.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
