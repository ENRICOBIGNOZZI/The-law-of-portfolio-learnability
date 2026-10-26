"""Sharpe train e OOS in pannelli separati, con scale verticali indipendenti."""

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from empirical_config import RESULTS_DIR
from plots_empirics.common import draw_panel, figure_style, figure_title, finish_figure, lambda_norm, save_figure, selections


def main(results_dir=RESULTS_DIR, year=None):
    figure_style()
    output_dir = results_dir / "plots" / "sharpe_in_sample"
    output_dir.mkdir(parents=True, exist_ok=True)
    pattern = f"profilo_{year}_*.csv" if year is not None else "profilo_*.csv"
    count = 0
    for file in sorted(results_dir.glob(pattern)):
        path = pd.read_csv(file, float_precision="round_trip")
        is_nn = "hidden_sizes" in path
        groups = list(path.groupby("hidden_sizes", sort=False)) if is_nn else [(None, path)]
        columns = min(3, len(groups))
        blocks = (len(groups) + columns - 1) // columns
        fig, axes = plt.subplots(2*blocks, columns, squeeze=False, sharex=True,
                                 figsize=(7.2 if is_nn else 3.6,
                                          2*blocks*(1.35 if blocks > 1 else 1.85)+.8),
                                 layout="constrained")
        cv, oracle = selections(path)
        norm = lambda_norm(path) if is_nn else None
        used = []
        for index, (sizes, group) in enumerate(groups):
            block, column = divmod(index, columns)
            for offset, (metric, split, color) in enumerate([
                ("sharpe_train", "In-sample", "#0072B2"),
                ("sharpe_test", "Out-of-sample", "#009E73"),
            ]):
                ax = axes[2*block+offset, column]
                draw_panel(ax, group, metric, cv, oracle, norm, color)
                ax.set_ylabel(split)
                ax.tick_params(axis="x", labelbottom=offset == 1)
                if offset == 1:
                    ax.set_xlabel(r"Local NTK complexity $C(\lambda)$" if is_nn else r"Portfolio complexity $C(\lambda)$")
                if offset == 0 and is_nn:
                    ax.set_title(f"Hidden layers: {sizes}", fontsize=8)
                used.append(ax)
        for ax in axes.flat:
            if ax not in used:
                ax.set_visible(False)
        fig.suptitle(figure_title(file) + "\nIndependent vertical scales", fontsize=10)
        fig.supylabel("Annualized Sharpe ratio", fontsize=8)
        finish_figure(fig, used, path, cv, oracle, norm)
        save_figure(fig, output_dir / file.stem)
        plt.close(fig)
        count += 1
    print(f"In-sample/OOS Sharpe in separate panels: {count} figures in {output_dir}")


if __name__ == "__main__":
    main(year=int(sys.argv[1]) if len(sys.argv) > 1 else None)
