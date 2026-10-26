"""Metriche mensili: Sharpe annualizzato ed equity sui rendimenti in eccesso."""

import numpy as np
import pandas as pd

from empirical_config import RESULTS_DIR


def sharpe(returns):
    values = np.asarray(returns, dtype=float)
    if len(values) < 2:
        return np.full(values.shape[1:], np.nan)
    volatility = values.std(axis=0, ddof=1)
    return np.divide(
        np.sqrt(12) * values.mean(axis=0), volatility,
        out=np.full_like(volatility, np.nan), where=volatility > 0,
    )


def equity(returns):
    # Con perdita >= 100% il capitale è azzerato, senza successive ripartenze.
    insolvent = returns.le(-1).cummax()
    return (1 + returns).cumprod().mask(insolvent, 0.0)


def strategy_returns(results_dir=RESULTS_DIR):
    files = sorted(results_dir.glob("rendimenti_[0-9][0-9][0-9][0-9]_*.csv"))
    if not files:
        raise ValueError(f"Nessun rendimento salvato in {results_dir}.")
    frames = [pd.read_csv(file, parse_dates=["date", "formation_date"]) for file in files]
    panel = pd.concat(frames, ignore_index=True)
    if panel.duplicated(["model", "window", "date"]).any():
        raise ValueError("Più rendimenti per lo stesso modello, finestra e mese.")
    # Confronta gli stessi refit anche mentre una finestra è ancora in calcolo.
    counts = panel.groupby("window")["model"].nunique()
    common_windows = counts.index[counts == panel["model"].nunique()]
    common = panel.loc[panel["window"].isin(common_windows)]
    # Le finestre di test si sovrappongono: usa il refit più recente, già disponibile.
    latest = common.sort_values("window").drop_duplicates(["model", "date"], keep="last")
    returns = latest.pivot(index="date", columns="model", values="portfolio_return").sort_index()
    # Le strategie sono confrontate esattamente sugli stessi mesi.
    returns = returns.dropna()
    if returns.empty or not np.isfinite(returns.to_numpy()).all():
        raise ValueError("Nessun periodo comune valido tra le strategie.")
    expected = pd.date_range(returns.index.min(), returns.index.max(), freq="ME")
    if not returns.index.equals(expected.rename("date")):
        raise ValueError("Mesi mancanti: non si può concatenare una equity continua.")
    return panel, latest, returns


def statistics(returns, target=1.0):
    returns = pd.Series(returns, dtype=float)
    wealth = equity(returns)
    peak = wealth.cummax().clip(lower=1.0)
    months = len(returns)
    return {
        "months": months,
        "mean_excess_annualized": 12 * returns.mean(),
        "volatility_annualized": np.sqrt(12) * returns.std(ddof=1),
        "sharpe": float(sharpe(returns)),
        "final_equity_excess": wealth.iloc[-1],
        "capital_exhausted": bool(returns.le(-1).any()),
        "cagr_excess": wealth.iloc[-1] ** (12 / months) - 1,
        "max_drawdown_excess": (wealth / peak - 1).min(),
        "hit_rate": returns.gt(0).mean(),
        "worst_month": returns.min(),
        "best_month": returns.max(),
        "Q": ((target - returns) ** 2).mean(),
    }
