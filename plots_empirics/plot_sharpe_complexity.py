"""Sharpe OOS rispetto alla complessità; un pannello per architettura NN."""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from empirical_config import RESULTS_DIR
from plots_empirics.common import draw_panel, figure_style, figure_title, finish_figure, lambda_norm, save_figure, selections


def main(results_dir=RESULTS_DIR, year=None):
    figure_style()
    output_dir = results_dir / "plots" / "sharpe_complexity"
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = f"profilo_{year}_*.csv" if year is not None else "profilo_*.csv"
    count = 0
    for file in sorted(results_dir.glob(pattern)):
        path = pd.read_csv(file, float_precision="round_trip")
        is_nn = "hidden_sizes" in path
        groups = list(path.groupby("hidden_sizes", sort=False)) if is_nn else [(None, path)]
        cv, oracle = selections(path)
        columns = min(3, len(groups))
        rows = (len(groups) + columns - 1) // columns
        fig, axes = plt.subplots(rows, columns, squeeze=False, sharex=True,
                                 figsize=(7.2 if is_nn else 3.6, 2.1*rows+.8 if is_nn else 3.2),
                                 layout="constrained")
        norm = lambda_norm(path) if is_nn else None
        used = []
        for ax, (sizes, group) in zip(axes.flat, groups):
            draw_panel(ax, group, "sharpe_test", cv, oracle, norm)
            ax.set_xlabel(r"Local NTK complexity $C(\lambda)$" if is_nn else r"Portfolio complexity $C(\lambda)$")
            ax.tick_params(axis="x", labelbottom=True)
            if is_nn:
                ax.set_title(f"Hidden layers: {sizes}", fontsize=8)
            used.append(ax)
        for ax in list(axes.flat)[len(groups):]:
            ax.set_visible(False)
        fig.suptitle(figure_title(file), fontsize=10)
        fig.supylabel("Annualized out-of-sample Sharpe ratio", fontsize=8)
        finish_figure(fig, used, path, cv, oracle, norm)
        save_figure(fig, output_dir / file.stem)
        plt.close(fig)
        count += 1
    print(f"OOS Sharpe / complexity: {count} figures in {output_dir}")


if __name__ == "__main__":
    main(year=int(sys.argv[1]) if len(sys.argv) > 1 else None)
