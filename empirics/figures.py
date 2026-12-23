"""Figures 11–15. Use the same line and color for a kernel throughout."""

from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, NullLocator
import numpy as np

INK = '#20262B'
# Match the simulation figures. Keep the same encoding for each kernel throughout.
STYLES = {
    'Linear': ('#717A80', (0, (2, 1.4))),
    'Quadratic': ('#347868', (0, (5, 1.6, 1, 1.6))),
    'Gaussian': ('#20485B', '-'),
    'Matérn 3/2': ('#934B4B', (0, (5, 2))),
    'ReLU NTK': ('#755C86', (0, (1, 1.4))),
}
PAIR = ['Gaussian', 'Matérn 3/2']


plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix',
        'pdf.fonttype': 42, 'font.size': 11, 'axes.labelsize': 12, 'axes.spines.top': False,
        'axes.spines.right': False, 'text.color': INK, 'axes.labelcolor': INK,
        'axes.edgecolor': INK, 'xtick.color': INK, 'ytick.color': INK, 'xtick.labelsize': 10,
        'ytick.labelsize': 10, 'legend.fontsize': 10.5, 'path.simplify': False})


def chart(height=4.2, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(7.2, height))
    fig.subplots_adjust(left=.105, right=.97, top=.92, bottom=.185, wspace=.34)
    for ax in np.atleast_1d(axes):
        ax.grid(color='#E4E8EA', lw=.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=.7, pad=3)
    return fig, axes


def line(ax, x, y, label, **kw):
    color, ls = STYLES[label]
    return ax.plot(x, y, color=color, ls=ls, label=label, **kw)[0]


def save(fig, ax, dest, name, cols, labels=None):
    handles = ax.get_legend_handles_labels()[0]
    fig.legend(handles, labels or [h.get_label() for h in handles],
               loc='lower center', bbox_to_anchor=(.52, .002), frameon=False,
               ncol=cols, columnspacing=1.35, handletextpad=.5, handlelength=2.6)
    fig.savefig(dest / (name + '.pdf'), metadata={'CreationDate': None})
    plt.close(fig)


def spectrum(dest, shares):
    fig, (a, b) = chart(4.0, 2)
    fig.subplots_adjust(left=.10, top=.893, bottom=.241, right=.973, wspace=.37)
    for ax, title in zip((a, b), ('A.  Full spectrum', 'B.  Estimation range')):
        ax.set(xscale='log', yscale='log', xlabel=r'Eigenvalue rank, $j$')
        ax.set_title(title, loc='left', pad=9, fontsize=12)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    a.set_ylabel('Share of total second moment')
    a.axvspan(6, 30, color='#E4E8EA', zorder=-1)
    a.set(xlim=(.88, 890), ylim=(3e-8, 2.4), yticks=10.**np.arange(-7, 1))
    b.set(xlim=(5.6, 32.2), ylim=(3.4e-5, 1.35e-3))
    for ax, ticks in [(a, [1, 3, 6, 10, 30, 100, 300, 708]), (b, [6, 8, 10, 15, 20, 25, 30])]:
        ax.set_xticks(ticks, labels=ticks)
    b.set_yticks([5e-5, 1e-4, 2e-4, 5e-4, 1e-3],
                 labels=[r'$5\times10^{-5}$', r'$10^{-4}$', r'$2\times10^{-4}$',
                         r'$5\times10^{-4}$', r'$10^{-3}$'])
    a.text(13.4, .18, 'Ranks 6–30', ha='center', fontsize=9.5)
    j = np.arange(6, 31)
    legend = []
    for name, marker, y in zip(PAIR, ['o', 's'], shares, strict=True):
        fit = np.polyfit(np.log(j), np.log(y[j-1]), 1)
        line(a, np.arange(1, len(y)+1), y, name, lw=1.65)
        line(b, j, np.exp(np.polyval(fit, np.log(j))), name, lw=1.55)
        b.plot(j, y[j-1], marker, color=STYLES[name][0], ms=4, mfc='white', mew=.95)
        legend.append(name + fr'  ($\widehat b={-fit[0]:.2f}$)')
    save(fig, b, dest, 'managed_spectrum', 2, legend)


def returns(dest, x, curves):
    fig, ax = chart()
    fig.subplots_adjust(left=.085, bottom=.195, top=.96)
    for label, curve in zip(STYLES, curves.T, strict=True):
        line(ax, x, curve, label, lw=1.55)
    ax.set(xlim=(x[0], x[-1]), ylim=(-.085, 6.05), yticks=range(7),
           ylabel='Cumulative log excess return')
    ticks = [x[0], *[date(y, 1, 1) for y in range(1985, 2020, 5)], x[-1]]
    ax.set_xticks(ticks, labels=[d.year for d in ticks])
    save(fig, ax, dest, 'equity_by_window', 5)


def fourier(dest, sr, err):
    for name, data, ylabel, limits, ticks in [
        ('fourier_rmse', err, 'Root mean squared kernel error', (0, .036), np.arange(0, .036, .005)),
        ('fourier_sharpe', sr, 'Annualized Sharpe ratio', (3.23, 3.825), np.arange(3.3, 3.81, .1))
    ]:
        fig, ax = chart(3.95)
        fig.subplots_adjust(left=.112, bottom=.24, top=.955)
        ax.set(xticks=[1, 4, 8, 12, 16, 20, 24], xlim=(.7, 24.3), ylim=limits,
               yticks=ticks, xlabel=r'Fourier features, $P$ (thousands)', ylabel=ylabel)
        if name == 'fourier_rmse':
            ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        for label, y, marker in zip(PAIR, data.T, ['o', 's']):
            line(ax, np.arange(1, 25), y, label, marker=marker, ms=4.5,
                 mfc='white', mew=1.1, lw=1.8)
        save(fig, ax, dest, name, 2)


def complexity(dest, profiles, name):
    fig, ax = chart(4.2)
    fig.subplots_adjust(left=.092, bottom=.235, top=.95)
    label = "Annualized Sharpe ratio" if name == "annual_2002" else "Mean annualized Sharpe ratio"
    ax.set(xlim=(0, 1.002), xticks=np.arange(0, 1.001, .1), ylabel=label,
           xlabel=r'Sample effective complexity, $\widehat{\mathcal{C}}_{K,N,T}(\lambda)$')
    if name == "annual_2002":
        ax.set(ylim=(-1.05, 8.05), yticks=np.arange(-1, 9))
    else:
        ax.margins(y=.09)
    for kernel, (x, y) in profiles.items():
        line(ax, x, y, kernel, lw=1.8)
        ax.plot(x[y.argmax()], y.max(), '*', ms=11, mec='white', mew=.65,
                mfc=STYLES[kernel][0], zorder=6)
    save(fig, ax, dest, name, 4)
