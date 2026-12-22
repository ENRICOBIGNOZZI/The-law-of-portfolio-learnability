"""Figures 5–10. Bands span the 2.5th and 97.5th percentiles across trials."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import (
    FuncFormatter,
    NullFormatter,
    PercentFormatter,
    MaxNLocator,
    LogLocator,
)
import numpy as np

from dgp import N, RHO

BLUE, RUST, GRAY = "#20485B", "#934B4B", "#717A80"
INK, GRID = "#20262B", "#E4E8EA"
TEAL, PURPLE = "#347868", "#755C86"
RULES = {"validation": ("Validation", BLUE, "o"), "plugin": ("Plug-in", RUST, "s")}
BAND = Patch(facecolor=GRAY, alpha=0.2, label="95% MC dispersion")
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": 11,
        "text.color": INK,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelsize": 12,
        "axes.linewidth": 0.8,
        "axes.titlesize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "lines.linewidth": 2.1,
        "lines.markersize": 3.5,
        "legend.fontsize": 9.5,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
    }
)


def chart(height=4.8):
    fig, ax = plt.subplots(figsize=(7.2, height), layout="constrained")
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, linewidth=0.65)
    return fig, ax


def legend(ax):
    ax.legend(
        loc="lower left",
        title="95% MC dispersion",
        title_fontsize=9,
        fancybox=False,
        edgecolor=GRID,
        framealpha=0.96,
        borderpad=0.65,
    )


def market(ax):
    ax.text(
        0.975, 0.96, rf"$\rho={RHO:g}$", transform=ax.transAxes, ha="right", va="top", fontsize=11
    )


def time_axis(ax, log=True):
    if log:
        ax.set_xscale("log")
        ax.set_xlim(1500 * 0.93, 10000 * 1.09)
        ax.set_xticks([1500, 2500, 5000, 10000])
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.set(xlim=(0, 10250), xticks=[0, 2500, 5000, 7500, 10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel(r"Training observations, $T$")


def line(ax, series, name, color, marker):
    center = series.mean()
    ax.fill_between(
        center.index, series.quantile(0.025), series.quantile(0.975), color=color, lw=0, alpha=0.14
    )
    ax.plot(center.index, center, color=color, marker=marker, ms=2.8, label=name)


def paths(ax, data, field):
    for rule, args in RULES.items():
        line(ax, data.groupby("T")[f"{field}_{rule}"], *args)


def sharpe(data, frontier):
    fig, ax = chart(height=5.0)
    paths(ax, data, "sharpe")
    ax.axhline(frontier, color=GRAY, lw=1.15, ls=(0, (5, 3)), label="Population frontier")
    ax.set(ylabel=r"$SR(\widehat W)$", ylim=(0.5, frontier * 1.09))
    time_axis(ax, False)
    market(ax)
    legend(ax)
    return fig


def gap(data, metric):
    fig, ax = chart()
    titles = {
        "loss": r"$\mathbb{E}[M_{N,t,t+1}(\widehat W)^2]-\mathbb{E}[M_{N,t,t+1}(W_N^\star)^2]$",
        "sharpe_gap": r"$SR(W^\star)-SR(\widehat W)$",
    }
    paths(ax, data, metric)
    tt = np.geomspace(1500, 10000, 250)
    anchor = data.loc[data["T"] == 1500, metric + "_validation"].mean()
    ax.plot(
        tt,
        anchor * (tt / 1500) ** (-2 / 3),
        color=INK,
        ls="--",
        lw=1.5,
        label=r"$T^{-2/3}$ reference",
    )
    ax.set(yscale="log", ylabel=titles[metric])
    if metric == "loss":
        ax.yaxis.labelpad = 3
    time_axis(ax)
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    market(ax)
    legend(ax)
    return fig


def frontier_lines(data, frontier):
    fig, (ax, gap) = plt.subplots(
        1,
        2,
        figsize=(8.0, 4.35),
        layout="constrained",
        gridspec_kw={"width_ratios": [2.15, 1], "wspace": 0.08},
    )
    for panel in [ax, gap]:
        panel.spines[["top", "right"]].set_visible(False)
        panel.set_axisbelow(True)
        panel.grid(axis="both" if panel is ax else "x", color=GRID, linewidth=0.65)
    target = 0.15
    vol = np.linspace(0, 0.20, 100)
    horizons = [20, 100, 450, 10000]
    colors = [BLUE, RUST, TEAL, PURPLE]
    styles = ["-", (0, (5, 2)), (0, (5, 2, 1, 2)), (0, (1.5, 1.8))]
    groups = data.groupby("T").sharpe_plugin
    ax.axvline(target, ls=":", color=GRAY, lw=1)
    ax.plot(vol, vol * frontier, color=INK, lw=1.45, ls=(0, (4, 2)), label="Population frontier")
    ax.scatter(target, target * frontier, color=INK, s=17, zorder=5)
    differences = []
    for t, color, style in zip(horizons, colors, styles):
        values = groups.get_group(t).dropna()
        if values.empty:
            # Small trial subsets can have no admissible plug-in estimate.
            differences.append(np.nan)
            continue
        slope = values.mean()
        ax.plot(
            vol,
            vol * slope,
            color=color,
            ls=style,
            lw=2,
            label=rf"$T={t:,}$  ($n={len(values)}$)".replace(",", r"{,}"),
        )
        ax.scatter(
            target,
            target * slope,
            s=25,
            facecolor=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
        )
        differences.append(10000 * target * (frontier - slope))
    ax.set(
        xlabel=r"Volatility, $\sigma$",
        ylabel=r"Expected excess return, $\mu$",
        xlim=(0, 0.20),
        ylim=(0, 0.24),
        xticks=np.arange(5) * 0.05,
        yticks=np.arange(5) * 0.05,
    )
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(rf"Plug-in, $N={N}$", loc="left", pad=10)
    ax.set_title(rf"$\rho={RHO:g}$", loc="right", pad=10)
    ax.legend(
        loc="upper left",
        fancybox=False,
        edgecolor=GRID,
        fontsize=8.5,
        framealpha=0.96,
        borderpad=0.6,
    )
    ax.text(
        target,
        0.007,
        r"$\bar{\sigma}$",
        ha="center",
        va="bottom",
        fontsize=10,
        bbox=dict(fc="white", ec="none", pad=1),
    )
    gap.set_title(r"Return gap at $\bar{\sigma}=15\%$", pad=10)
    largest = np.nanmax(differences)
    gap.set(
        yticks=range(len(horizons)),
        yticklabels=[f"T = {t:,}" for t in horizons],
        ylim=(len(horizons) - 0.4, -0.6),
        xlim=(0, 1.26 * largest),
        xlabel="Basis points per year",
    )
    gap.tick_params(axis="y", length=0, pad=5, labelsize=9)
    gap.xaxis.set_major_locator(MaxNLocator(3))
    gap.barh(range(len(horizons)), differences, height=0.34, color=colors)
    for i, value in enumerate(differences):
        if np.isfinite(value):
            gap.text(value + 0.035 * largest, i, f"{value:.0f}", va="center", fontsize=10)
        else:
            gap.text(0.035 * largest, i, "n/a", va="center", fontsize=10)
    return fig


def profile(summary, frontier, complexity):
    """Figures 8 and 9 use the same portfolios and vertical scale."""
    # Match the paper's plot area in PDF points, with the legend below the axes.
    width, height = 476.19687, 421.587
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([39.2975 / width, 105.592 / height, 424.08 / width, 293.832 / height])
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.54)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_linewidth(0.72)
    ax.tick_params(length=2.4, width=0.62, labelsize=8.9)
    colors = [BLUE, RUST, TEAL, PURPLE]
    styles = ["-", (0, (3.7, 1.6)), (0, (6.4, 1.6, 1, 1.6)), (0, (1, 1.65))]
    lines = []
    for (t, g), color, style in zip(summary.groupby("T"), colors, styles, strict=True):
        best = g.loc[g.peak].iloc[0]
        x = g.dimension / t if complexity else g.dimension
        peak = best.dimension / t if complexity else best.dimension
        label = f"{peak:.2%}" if complexity else f"{peak:g}"
        ax.fill_between(x, g.p025, g.p975, color=color, alpha=0.085, lw=0)
        (line,) = ax.plot(
            x, g["mean"], color=color, lw=1.95, ls=style, label=f"T = {t:,}, peak at {label}"
        )
        lines.append(line)
        ax.scatter(
            peak,
            best["mean"],
            marker="*",
            s=132,
            color=color,
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )
    ref = ax.axhline(frontier, color=GRAY, ls=(0, (3.7, 1.6)), lw=1.2, label="Population frontier")
    visible = summary[summary.dimension <= 0.02 * summary["T"]]
    ax.set(ylim=(visible.p025.min() - 0.022, frontier + 0.011), yticks=np.arange(0.98, 1.121, 0.02))
    if complexity:
        ax.set(xlim=(0, 0.02), xticks=np.arange(0, 0.0201, 0.004))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 1))
        label = r"Effective complexity, $C(\lambda)=\widehat{\mathcal{N}}(\lambda)/T$"
    else:
        ax.set(xlim=(0, 100), xticks=np.arange(0, 101, 20))
        label = r"Effective dimension, $\widehat{\mathcal{N}}(\lambda)$"
    ax.set_xlabel(label, fontsize=11, labelpad=4 if complexity else 4.5)
    ax.set_ylabel("Annualized out-of-sample Sharpe ratio", fontsize=11, labelpad=4)
    ax.set_title(rf"$N={N}$", loc="left", fontsize=12 if complexity else 11, pad=10)
    ax.set_title(rf"$\rho={RHO:g}$", loc="right", fontsize=11, pad=10)
    ax.legend(
        handles=lines + [BAND, ref],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17786 if complexity else -0.177),
        ncol=2,
        frameon=False,
        fontsize=10.5,
        handlelength=2.0,
        handletextpad=0.8,
        borderaxespad=0,
    )
    return fig
