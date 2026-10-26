from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


DATA_DIR = Path(__file__).resolve().parent / "data" / "JKP_USA"
TARGET = "ret_exc_lead1m"

METADATA = {
    "id", "eom", "excntry", "gvkey", "permno",
    "size_grp", "me", TARGET,
}

REFERENCE_FILE = DATA_DIR / "JKP_USA_2024.parquet"

CHARACTERISTICS = [
    column
    for column in pq.read_schema(REFERENCE_FILE).names
    if column not in METADATA
]


def load_data(YEAR):
    df = pd.read_parquet(
        DATA_DIR / f"JKP_USA_{YEAR}.parquet",
        columns=["eom", "id", "size_grp", TARGET] + CHARACTERISTICS,
        dtype_backend="pyarrow",
        use_threads=False,
    )

    # Esclude nano cap e osservazioni senza gruppo dimensionale.
    df = df.loc[
        df["size_grp"].isin(["micro", "small", "large", "mega"])
    ].copy()

    # Conserva tutte le caratteristiche, anche quelle interamente mancanti.
    df[CHARACTERISTICS] = (
        df[CHARACTERISTICS]
        .apply(pd.to_numeric, errors="coerce")
        .replace([float("inf"), -float("inf")], pd.NA)
    )

    # Applica la soglia PRIMA di imputare i mancanti.
    missing_share = df[CHARACTERISTICS].isna().mean(axis=1)
    df = df.loc[missing_share <= 0.30].copy()

    # Mantiene il target, senza imputarlo o usarlo nel filtro del 30%.
    df = df.set_index("eom")
    df.index = pd.DatetimeIndex(df.index)
    df = df[["id"] + CHARACTERISTICS + [TARGET]].sort_index(kind="stable")

    return df, CHARACTERISTICS.copy()


def ranked_data(df, characteristics):
    grouped = df.groupby(level=0)[characteristics]

    ranks = grouped.rank(method="average")
    counts = grouped.transform("count")

    # Ranking tra 0 e 1; mancanti e casi con <= 1 valore diventano 0.5.
    df[characteristics] = (
        (ranks - 1) / (counts - 1).where(counts > 1)
    ).fillna(0.5)

    return df


if __name__ == "__main__":
    YEAR = 2024

    df, characteristics = load_data(YEAR=YEAR)
    df = ranked_data(df, characteristics)

    print(df)
