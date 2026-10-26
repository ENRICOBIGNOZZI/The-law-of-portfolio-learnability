"""Shared, compact manuscript style; only final PNG assets are exported."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter,MaxNLocator
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'results_simulations/test_parameter_regimes'
PAPER=ROOT/'paper' if (ROOT/'paper/main.tex').exists() else ROOT
FIGURES=PAPER/'simulations_figures'
# Baseline N=5 / rho=0.5 is navy in every comparison.
BLUE='#233F5B';ORANGE='#AD704B';GREEN='#337F7D';GRAY='#646B73'
COLORS=[GREEN,BLUE,ORANGE]
MARKERS=['o','s','^']
BAND_ALPHA=.10
STAR=np.sqrt(12)
plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
    'mathtext.fontset':'dejavuserif','font.size':9,'axes.labelsize':9.5,
    'xtick.labelsize':8,'ytick.labelsize':8,'legend.fontsize':8,
    'axes.linewidth':.65,'axes.edgecolor':'#68727C',
    'text.color':'#242C34','axes.labelcolor':'#242C34',
    'xtick.color':'#46515B','ytick.color':'#46515B',
    'lines.linewidth':1.65,'lines.markersize':3.4,
    'lines.solid_capstyle':'round','lines.solid_joinstyle':'round',
    'savefig.dpi':450,'figure.facecolor':'white','legend.framealpha':.96})


def canvas(height=2.95):
    fig,axes=plt.subplots(1,2,figsize=(7.1,height),layout='constrained')
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.grid(color='#E8EBEE',lw=.45);ax.set_axisbelow(True)
        ax.tick_params(length=3,width=.65)
    return fig,axes


def panel(ax,title):
    ax.text(.035,.965,title,transform=ax.transAxes,ha='left',va='top',fontsize=9.5,
            bbox=dict(facecolor='white',edgecolor='none',alpha=.9,pad=2))


def legend(ax,loc='lower right',**kwargs):
    return ax.legend(loc=loc,frameon=True,fancybox=False,edgecolor='#E2E6EA',
                     borderpad=.5,labelspacing=.35,handlelength=2.,**kwargs)


def time_axis(ax):
    ax.set_xlim(0,10300);ax.set_xticks([0,2500,5000,7500,10000])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x/1000:g}k' if x else '0'))
    ax.set_xlabel(r'Training observations, $T$')


def curve(ax,g,metric,color,label,marker='o'):
    g=g.sort_values('T_train')
    ax.plot(g.T_train,g[metric],color=color,marker=marker,label=label,
            markerfacecolor='white',markeredgewidth=.95,zorder=3)
    ax.fill_between(g.T_train,g[metric+'_lower'],g[metric+'_upper'],color=color,alpha=BAND_ALPHA,lw=0)


def save(fig,name):
    FIGURES.mkdir(parents=True,exist_ok=True)
    path=FIGURES/name
    fig.savefig(path,dpi=450)
    plt.close(fig)
    print(path,flush=True)
