"""Section VII.A. Match formation characteristics to the following month's return."""

from pathlib import Path

import numpy as np
import pandas as pd

SIGNALS = Path(__file__).with_name("characteristics.txt").read_text().splitlines()


def prepare(characteristics, metadata, panel):
    """Build the 719 monthly cross sections needed through December 2022."""
    panel.mkdir(parents=True, exist_ok=True)
    records = []
    keys = ["id", "eom"]
    for year in range(1963, 2023):
        print(f"Preparing {year}", flush=True)
        z = pd.read_parquet(characteristics / f"JKP_USA_{year}.parquet",
                            columns=keys + SIGNALS)
        meta = pd.read_parquet(metadata / f"{year}.parquet")
        z["eom"] = pd.to_datetime(z.eom)
        meta["eom"] = pd.to_datetime(meta.eom)
        frame = z.merge(meta, on=keys, validate="one_to_one")
        if len(frame) != len(z) or len(frame) != len(meta):
            raise ValueError(f"Unmatched stock-months in {year}")

        # December formation needs the next January. Never screen on a future return.
        returns = meta[keys + ["ret", "ret_exc"]]
        if year < 2022:
            later = pd.read_parquet(metadata / f"{year+1}.parquet", columns=returns.columns.tolist())
            later["eom"] = pd.to_datetime(later.eom)
            returns = pd.concat([returns, later[later.eom.dt.month == 1]])
        returns = returns.set_index(keys)
        for t, stocks in frame.groupby("eom"):
            if t >= pd.Timestamp("2022-12-01"):
                break
            eligible = stocks.size_grp.notna() & (stocks.size_grp != "nano")
            stocks = stocks[eligible].sort_values("id")
            values = stocks[SIGNALS].replace([np.inf, -np.inf], np.nan)
            values = values[values.isna().mean(axis=1) <= .30]
            stocks = stocks.loc[values.index]
            # Rank among observed values. Missing and constant signals get the midpoint.
            Z = (values.rank() - 1) / (values.count() - 1) - .5
            Z = Z.fillna(0).to_numpy(np.float32)
            payoff = t + pd.offsets.MonthEnd()
            ids = stocks.id.to_numpy(np.int64)
            following = returns.reindex(pd.MultiIndex.from_product([ids, [payoff]]))
            lead = stocks.ret_exc_lead1m.to_numpy()
            keyed = following.ret_exc.to_numpy()
            if np.any(np.abs(lead - keyed) > 1e-10):
                raise ValueError(f"Inconsistent lead returns at {t.date()}")
            R = np.where(np.isnan(lead), keyed, lead)
            rf = (following.ret - following.ret_exc).median()
            records.append((payoff.date(), len(ids), rf))
            np.savez(panel / f"{len(records)-1:03}.npz", Z=Z, R=np.nan_to_num(R), ids=ids)

    calendar = pd.DataFrame(records, columns=["date", "N", "rf"])
    dates = pd.date_range("1963-02-28", "2022-12-31", freq="ME")
    np.testing.assert_array_equal(calendar.date, dates.date)
    calendar.to_csv(panel / "calendar.csv", index=False)


def month(panel, t):
    with np.load(panel / f"{t:03}.npz") as data:
        return data["Z"], data["R"], data["ids"]
