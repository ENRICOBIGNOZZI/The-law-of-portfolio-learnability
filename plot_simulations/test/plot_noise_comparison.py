"""Due figure diagnostiche: stessi 32 seed, rumore e penalty fissati sui piloti."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, LogLocator

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'plot_simulations'))
from plot_style import figure, finish

OUT=ROOT/'results_simulations/test_noise_sensitivity'
BASE=ROOT/'results_simulations/test_kernel_alignment'


def main():
    config=json.loads((OUT/'config.json').read_text())
    assert config['status']=='complete' and config['calibration_and_confirmation_disjoint']
    summary=pd.read_csv(OUT/'summary.csv')
    raw=pd.read_csv(OUT/'comparison_trials.csv')
    pilots=pd.read_csv(BASE/'early_regime_pilots.csv')
    pilot=pilots[(pilots.scenario=='fixed_SR')&np.isclose(pilots.noise_variance,.01)
        &np.isclose(pilots.lambda_factor,config['lambda_factor'])&(pilots.T_train>=1000)]
    files=[]
    for column,source,label,name in [
        ('loss','regret',r'Excess loss, $Q(\widehat W)-Q(W^\star)$','loss_rate_noise.png'),
        ('SR_gap','SR_gap',r'$SR(W^\star)-SR(\widehat W)$','sharpe_rate_noise.png')]:
        fig,ax=figure()
        for variance,color,marker,legend in [
            (1.,'#7A7A7A','s',r'$\sigma_\varepsilon^2=1$, baseline $\lambda_T$'),
            (.01,'#0072B2','o',r'$\sigma_\varepsilon^2=0.01$, $0.1\lambda_T$')]:
            g=summary[np.isclose(summary.sigma_eps_squared,variance)].sort_values('T_train')
            expected=raw[np.isclose(raw.sigma_eps_squared,variance)].groupby('T_train')[source].mean()
            np.testing.assert_allclose(g[column],expected,rtol=1e-11,atol=1e-13)
            ax.plot(g.T_train,g[column],color=color,marker=marker,label=legend)
            ax.fill_between(g.T_train,g[column+'_lower'],g[column+'_upper'],color=color,alpha=.13)
        means=pilot.groupby('T_train')[source].mean()
        amplitude=np.exp(np.mean(np.log(means)+2/3*np.log(means.index)))
        time=np.geomspace(20,10000,150)
        ax.plot(time,amplitude*time**(-2/3),'--',color='#252525',linewidth=1.3,label=r'$T^{-2/3}$ (pilot level)')
        ax.set_xscale('log');ax.set_yscale('log')
        ax.set_xlim(18,10600)
        ax.xaxis.set_major_locator(FixedLocator([20,50,100,500,2000,10000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_locator(LogLocator(base=10,subs=(1,2,5),numticks=8))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y,pos: f'{y:g}' if y>=.0001 else rf'${y/10**np.floor(np.log10(y)):g}\times10^{{{int(np.floor(np.log10(y)))}}}$'))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.grid(False,which='minor')
        ax.set_xlabel(r'Training observations, $T$');ax.set_ylabel(label)
        ax.margins(y=.18)
        # Controllo della legenda prima del salvataggio definitivo.
        legend=ax.legend(loc='lower left',title='95% Monte Carlo intervals',fontsize=9)
        fig.canvas.draw()
        box=legend.get_window_extent(fig.canvas.get_renderer())
        for line in ax.lines[:2]:
            points=ax.transData.transform(np.column_stack([line.get_xdata(),line.get_ydata()]))
            assert not any(box.contains(*p) for p in points)
        legend.remove()
        finish(fig,ax,OUT,name,r'$N=30,\quad \rho=0.5$','lower left')
        files.append(name)
    (OUT/'plot_verification.json').write_text(json.dumps(dict(status='passed',figures=2,
        raw_replica_values_match=True,T_min=20,T_max=10000,files=files),indent=2))
    print('Due PNG di conferma fuori dai piloti, 32 storie, T=20..10000.')


if __name__=='__main__':
    main()
