"""Check the numbers printed in Section VII against the CSV files in results/."""

import argparse
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def check(results):
    archive = ROOT / "paper/portfolio.zip"
    if not archive.is_file():
        print("Skipping Section VII manuscript checks (local archive unavailable).")
        return
    with ZipFile(archive) as source:
        tex = source.read("empirics.tex").decode()
    tables = re.findall(r"\\begin{table}(.+?)\\end{tabular\*}", tex, re.S)
    tables.append(tex.split("figures/mean_annual.pdf")[1].split(r"\bottomrule")[0])
    files = ["table_I", "table_II", "table_III", "table_IV", "table_V", "figure_16"]
    for name, table in zip(files, tables, strict=True):
        header = [0, 1] if name == "table_I" else 0
        data = pd.read_csv(results / f"{name}.csv", index_col=0, header=header)
        values = data.to_numpy()
        if name == "table_III":
            # The paper places three blocks of eight rows side by side.
            values = np.hstack(np.split(values, 3))
        printed = re.findall(r"-?\d+\.\d{3}", table)
        computed = [f"{value:.3f}" for value in values.flat]
        np.testing.assert_array_equal(computed, printed, err_msg=name)
        print(f"{name}  {len(printed)} values match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    check(parser.parse_args().results)
