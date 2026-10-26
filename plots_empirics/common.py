"""Stile dei grafici empirici e marcatori delle due selezioni."""

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, SymmetricalLogLocator
from cycler import cycler
import numpy as np


MODEL_NAMES = {
    "linear": "Linear kernel", "polynomial2": "Polynomial kernel (degree 2)",
    "gaussian": "Gaussian kernel", "matern": "Matérn kernel",
    "NN1": "One-hidden-layer network", "NN2": "Two-hidden-layer network",
}
CV_COLOR, ORACLE_COLOR = "#D55E00", "#0072B2"


def figure_style():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8,
        "axes.labelsize": 8, "axes.titlesize": 9, "axes.linewidth": .7,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.prop_cycle": cycler(color=["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]),
    })


def figure_title(file):
    _, year, model = file.stem.split("_", 2)
    return f"{MODEL_NAMES[model]}\nRolling window starting in {year}"


def save_figure(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=.04)
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=.04)


def selections(path):
    cv = path.loc[path.Q_validation.idxmin()]
    finite = path.loc[np.isfinite(path.sharpe_test)]
    oracle = finite.loc[finite.sharpe_test.idxmax()] if len(finite) else None
    return cv, oracle


def lambda_norm(path):
    positive = path.loc[path["lambda"] > 0, "lambda"]
    if positive.empty:
        return None
    return LogNorm(positive.min(), max(positive.max(), positive.min()*10))


def draw_panel(ax, group, metric, cv, oracle, norm=None, color="tab:blue"):
    finite = group.loc[np.isfinite(group[metric]) & np.isfinite(group.complexity)]
    if "hidden_sizes" in group:
        positive = finite.loc[finite["lambda"] > 0]
        ax.scatter(positive.complexity, positive[metric], c=positive["lambda"],
                   norm=norm, cmap="viridis", s=7, alpha=.8, linewidths=0)
    else:
        curve = finite.sort_values("complexity")
        ax.plot(curve.complexity, curve[metric], ".-", color=color, markersize=2, linewidth=.9)
    zero = finite.loc[finite["lambda"] == 0]
    ax.scatter(zero.complexity, zero[metric], marker="x", color="black", s=24, linewidths=1, zorder=4)
    if cv.name in finite.index:
        ax.scatter(cv.complexity, cv[metric], s=65, facecolors="none",
                   edgecolors=CV_COLOR, linewidths=1.5, zorder=5)
    if oracle is not None and oracle.name in finite.index:
        ax.scatter(oracle.complexity, oracle[metric], marker="*", s=85,
                   color=ORACLE_COLOR, edgecolors="white", linewidths=.4, zorder=6)
    if len(finite) and finite[metric].abs().max() > 10:
        ax.set_yscale("symlog", linthresh=1)
        locator = SymmetricalLogLocator(linthresh=1, base=10)
        locator.set_params(numticks=6)
        ax.yaxis.set_major_locator(locator)
        ax.text(.02, .97, "Symlog scale", transform=ax.transAxes, va="top", fontsize=7)
    else:
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.ticklabel_format(axis="y", useOffset=False)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.grid(alpha=.18, linewidth=.5)
    ax.spines[["top", "right"]].set_visible(False)
    ax.margins(x=.04, y=.12)


def finish_figure(fig, axes, path, cv, oracle, norm):
    def label(row, text):
        architecture = f" {row.hidden_sizes}" if "hidden_sizes" in row else ""
        if row['lambda'] == 0:
            value = "0"
        else:
            mantissa, exponent = f"{row['lambda']:.1e}".split("e")
            value = rf"{float(mantissa):g}\times 10^{{{int(exponent)}}}"
        return f"{text}{architecture}: $\\lambda={value}$"

    handles = [Line2D([], [], marker="o", linestyle="none", markersize=6,
                      markerfacecolor="none", markeredgecolor=CV_COLOR, markeredgewidth=1.5,
                      label=label(cv, "Validation selection"))]
    if oracle is not None:
        handles.append(Line2D([], [], marker="*", color=ORACLE_COLOR, linestyle="none",
                              markersize=8, label=label(oracle, "Ex-post OOS maximum")))
    if path["lambda"].eq(0).any():
        handles.append(Line2D([], [], marker="x", color="black", linestyle="none", label=r"$\lambda=0$"))
    fig.legend(handles=handles, loc="outside lower center", ncol=2 if "hidden_sizes" in path else 1,
               fontsize=7, frameon=False)
    if "hidden_sizes" in path and norm is not None:
        mappable = plt.cm.ScalarMappable(norm=norm, cmap="viridis")
        bar = fig.colorbar(mappable, ax=axes, shrink=.8, pad=.025, label=r"Regularization $\lambda$")
        bar.set_ticks(np.geomspace(norm.vmin, norm.vmax, 5))
        bar.minorticks_off()
