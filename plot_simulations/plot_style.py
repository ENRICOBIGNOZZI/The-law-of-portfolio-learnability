"""Stile comune e selezione dei pannelli; i quattro script restano separati."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

T_MAX = 10000
N_REFERENCE = 30
RHO_REFERENCE = .5
COLORS = ['#0072B2', '#D55E00', '#009E73']
MARKERS = ['o', 's', '^']

plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
    'mathtext.fontset': 'dejavuserif', 'font.size': 10.5,
    'axes.labelsize': 11, 'axes.linewidth': .8,
    'xtick.labelsize': 9.5, 'ytick.labelsize': 9.5,
    'legend.fontsize': 9, 'legend.title_fontsize': 8.5,
    'lines.linewidth': 1.65, 'lines.markersize': 3.7,
    'savefig.dpi': 300, 'figure.facecolor': 'white',
})


def panels(data, metric):
    """Due confronti e una figura per ciascuna economia, senza duplicare N=30,rho=.5."""
    for key, subset, title in [
        ('rho', data[data.N == N_REFERENCE], rf'$N={N_REFERENCE}$'),
        ('N', data[data.rho == RHO_REFERENCE], rf'$\rho={RHO_REFERENCE:g}$'),
    ]:
        curves=[]
        for j,(value,curve) in enumerate(subset.groupby(key)):
            label=rf'$\rho={value:g}$' if key=='rho' else rf'$N={value:g}$'
            curves.append((label,curve,COLORS[j],MARKERS[j]))
        yield f'{metric}_{key}.png',title,curves,N_REFERENCE,RHO_REFERENCE
    for (N,rho),curve in data.groupby(['N','rho']):
        tag=f'N{int(N)}_rho{rho:g}'.replace('.','p')
        title=rf'$N={int(N)},\quad \rho={rho:g}$'
        yield f'singoli/{metric}_{tag}.png',title,[(r'Estimated $\widehat W$',curve,COLORS[0],'o')],int(N),float(rho)


def figure():
    fig,ax=plt.subplots(figsize=(6.2,4.3),layout='constrained')
    ax.spines[['top','right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(color='#E1E5EA',linewidth=.65)
    ax.tick_params(direction='out',length=3.5,width=.7)
    return fig,ax


def time_axis(ax):
    ax.set_xlim(0,T_MAX*1.025)
    ax.set_xticks([0,2500,5000,7500,T_MAX])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
    ax.set_xlabel(r'Training observations, $T$')


def finish(fig,ax,folder,name,title,location,caption='95% Monte Carlo intervals'):
    # Titolo, legenda e descrizione delle bande rimangono dentro gli assi.
    ax.text(.035,.96,title,transform=ax.transAxes,ha='left',va='top',
            fontsize=11.5,bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2))
    legend=ax.legend(loc=location,title=caption,frameon=True,framealpha=.96,
                    edgecolor='#D8DCE2',fancybox=False,borderpad=.65,labelspacing=.5)
    legend.get_frame().set_linewidth(.65)
    path=Path(folder)/'plots'/name
    path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
