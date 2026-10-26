"""Equity delle strategie selezionate in validation, sullo stesso periodo OOS."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from empirical_config import RESULTS_DIR
from performance import equity, strategy_returns
from plots_empirics.common import MODEL_NAMES, figure_style, save_figure


def main(results_dir=RESULTS_DIR):
    figure_style()
    _, _, returns = strategy_returns(results_dir)
    returns = returns[[name for name in MODEL_NAMES if name in returns]]
    wealth = equity(returns)
    # Include il capitale iniziale, prima del primo rendimento realizzato.
    baseline = pd.DataFrame(1.0, index=[wealth.index[0] - pd.offsets.MonthEnd(1)], columns=wealth.columns)
    wealth = pd.concat([baseline, wealth])
    wealth.index.name = "date"
    wealth.to_csv(results_dir / "equity.csv")
    output_dir = results_dir / "plots" / "equity"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    wealth.rename(columns=MODEL_NAMES).plot(ax=ax, linewidth=1.1)
    wide = wealth.to_numpy().max() > 10
    if wide:
        ax.set_yscale("symlog", linthresh=1)
    ax.axhline(1, color="0.5", linestyle="--", linewidth=.6, zorder=0)
    ax.set(xlabel="Return realization date", ylabel="Compounded excess-return index",
           title="Out-of-sample portfolio performance\nTraining-sample mean gross exposure = 1"
                 + (" (symlog scale)" if wide else ""))
    ax.legend(title=None, fontsize=7, frameon=False)
    ax.grid(alpha=.18, linewidth=.5)
    ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, output_dir / "equity")
    plt.close(fig)
    print(f"Equity for {len(returns.columns)} strategies over {len(returns)} months in {output_dir}")


if __name__ == "__main__":
    main()
