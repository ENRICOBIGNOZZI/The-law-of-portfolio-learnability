"""Simple PNG diagnostics; all points, independent test population evaluation."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from plot_style import plt, figure, finish, time_axis

OUT=Path(__file__).resolve().parents[2]/'results_simulations/test_parameter_regimes'
COLORS=['#0072B2','#D55E00','#009E73','#8C5AA8']
METRICS={'SR':r'$SR(\widehat W)$',
         'loss':r'$Q(\widehat W)-Q(W^\star)$',
         'SR_gap':r'$SR(W^\star)-SR(\widehat W)$'}


def panels(df):
    rho=df[df['case']=='heterogeneous_N5']
    yield 'rho',r'$N=5,\ \gamma=1$',[(rf'$\rho={r:g}$',g) for r,g in rho.groupby('rho')]
    stocks=df[(df.rho==.5)&df['case'].isin(['heterogeneous_N2','heterogeneous_N5'])]
    yield 'N',r'$\rho=0.5,\ \gamma=1$',[(rf'$N={int(n)}$',g) for n,g in stocks.groupby('N')]
    noise=df[(df.rho==.5)&df['case'].isin(['low_noise_N5','heterogeneous_N5','high_noise_N5'])]
    yield 'noise',r'$N=5,\ \rho=0.5$'+'\n'+r'Both innovation variances $\times\gamma$',[(rf'$\gamma={v:g}$',g) for v,g in noise.groupby('gamma')]
    for (case,rho),g in df.groupby(['case','rho']):
        title=rf'$N={int(g.N.iloc[0])},\ \rho={rho:g},\ \gamma={g.gamma.iloc[0]:g}$'
        yield f'singoli/{case}_rho{rho:g}',title,[(r'Estimated $\widehat W$',g)]


def main():
    df=pd.read_csv(OUT/'summary.csv')
    raw=pd.read_csv(OUT/'confirmation_trials.csv')
    constants=pd.read_csv(OUT/'constant_policy_refinement.csv').query('states==131072').set_index('case')
    output=[]
    for metric,ylabel in METRICS.items():
        for key,title,curves in panels(df):
            fig,ax=figure()
            allvals=[]
            for j,(label,g) in enumerate(curves):
                g=g.sort_values('T_train');color=COLORS[j]
                source=raw[(raw['case']==g['case'].iloc[0])&(raw.rho==g.rho.iloc[0])]
                truth=source.groupby('T_train')[metric].mean().reindex(g.T_train)
                np.testing.assert_allclose(g[metric],truth,rtol=2e-12,atol=2e-14)
                ax.plot(g.T_train,g[metric],color=color,marker='o',label=label)
                assert np.all(g[metric+'_lower']<=g[metric+'_upper'])
                ax.fill_between(g.T_train,g[metric+'_lower'],g[metric+'_upper'],color=color,alpha=.13,linewidth=0)
                allvals.extend(g[metric+'_upper'])
                if metric=='SR' and key=='noise':
                    ax.axhline(g.SR_star.iloc[0],color=color,ls='--',lw=1.,label=rf'$SR(W^\star),\ \gamma={g.gamma.iloc[0]:g}$')
                    allvals.append(g.SR_star.iloc[0])
            if metric=='SR':
                if key!='noise':
                    star=curves[0][1].SR_star.iloc[0]
                    ax.axhline(star,color='#333333',ls='--',lw=1.1,label=r'$SR(W^\star)$')
                    allvals.append(star)
                if len(curves)==1 or key=='rho':
                    case=curves[0][1]['case'].iloc[0]
                    ax.axhline(constants.loc[case,'SR_constant'],color='#777777',ls=':',lw=1.,label='Constant policy')
                time_axis(ax)
                zoom=ax.inset_axes([.08,.12,.40,.25])
                for j,(_,g) in enumerate(curves):
                    early=g[g.T_train<=1000].sort_values('T_train')
                    zoom.plot(early.T_train,early.SR,color=COLORS[j],marker='o',markersize=2.4,lw=1.)
                    zoom.fill_between(early.T_train,early.SR_lower,early.SR_upper,color=COLORS[j],alpha=.13,linewidth=0)
                zoom.set_xlim(0,1030);zoom.set_xticks([0,500,1000])
                zoom.tick_params(labelsize=7,length=2)
                zoom.set_title(r'$T\leq 1{,}000$',fontsize=8,pad=3)
                zoom.grid(color='#E1E5EA',linewidth=.4)
                zoom.spines[['top','right']].set_visible(False)
                ax.set_ylim(min(0.,df.SR_lower.min()),max(allvals)*1.18)
                location='lower right';caption='24 histories; 95% MC intervals'
            else:
                # A reference exponent with a declared, descriptive vertical anchor.
                anchor=next((g for _,g in curves if g['case'].iloc[0]=='heterogeneous_N5' and g.rho.iloc[0]==.5),curves[0][1])
                level=float(anchor.set_index('T_train').loc[200,metric])
                t=np.array([20,10000])
                ax.plot(t,level*(t/200)**(-2/3),color='#333333',ls='--',lw=1.2,label=r'Reference $T^{-2/3}$')
                ax.set_xscale('log');ax.set_yscale('log')
                ax.set_xlim(17,12000);ax.margins(y=.25)
                ax.set_xlabel(r'Training observations, $T$')
                location='lower left';caption='95% MC intervals; reference at T=200'
            ax.set_ylabel(ylabel)
            name=f'{metric}_{key}.png' if '/' not in key else f'{key}_{metric}.png'
            finish(fig,ax,OUT,name,title,location,caption)
            output.append(name)
    dep=pd.read_csv(OUT/'dependence_summary.csv')
    dep=dep[(dep['case']=='heterogeneous_N5')&(dep.lag==1)]
    fig,ax=figure()
    for j,(series,label) in enumerate([('loading','Loading'),('oracle_score','Oracle score')]):
        g=dep[dep.series==series].sort_values('rho')
        ax.errorbar(g.rho,g['mean'],yerr=1.96*g['std']/np.sqrt(g.replications),
                    marker='o',color=COLORS[j],label=label,capsize=3)
    ax.axhline(0,color='#777777',lw=.8)
    ax.set_xlabel(r'Latent persistence, $\rho$');ax.set_ylabel('Lag-one autocorrelation')
    ax.set_ylim(-.08,1.2)
    finish(fig,ax,OUT,'dependence_rho.png',r'$N=5,\ \gamma=1$','center left','24 histories; 95% MC intervals')
    output.append('dependence_rho.png')
    report=dict(figures=len(output),files=output,T_max=int(df.T_train.max()),all_plotted_means_verified=True,
                complete_grid=True,negative_gaps_clipped=False,main_figures_replaced=False,
                scope='alternative loading sensitivity; not a replacement of the original paper DGP')
    (OUT/'plot_verification.json').write_text(json.dumps(report,indent=2))
    print(f'{len(output)} PNG figures saved in {OUT}/plots',flush=True)

if __name__=='__main__':main()
