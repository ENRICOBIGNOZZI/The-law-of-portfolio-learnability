"""Figure 4: fixed-T penalty sweeps, evaluated out of sample; no peak retuning."""
from paper_style import *

df=pd.read_csv(DATA/'profile_summary.csv')
fig,axes=canvas(3.15)
for ax,T,letter in zip(axes,[200,10000],['a','b']):
    for j,N in enumerate([2,5]):
        g=df[(df.N==N)&(df.T_train==T)].sort_values('complexity_population')
        ax.plot(g.complexity_population,g.SR,color=COLORS[j],label=rf'$N={N}$')
        ax.fill_between(g.complexity_population,g.SR_lower,g.SR_upper,color=COLORS[j],alpha=BAND_ALPHA,lw=0)
        selected=g[g.selected]
        ax.scatter(selected.complexity_population,selected.SR,color=COLORS[j],marker='D',s=24,zorder=5,edgecolors='white',linewidths=.5)
    ax.axhline(STAR,color=GRAY,ls='--',lw=1.,label=r'$SR(W^\star)$')
    ax.plot([],[],color=GRAY,marker='D',ls='',ms=4,label='Pilot penalty')
    ax.set_xlim(0,1020);ax.set_xticks([0,250,500,750,1000]);ax.set_ylim(-.4,4.1)
    ax.set_xlabel(r'Population effective complexity, $\mathcal{C}(\lambda)$')
    ax.set_ylabel(r'$SR(\widehat W)$');panel(ax,rf'({letter}) $T={T:,},\ \rho=0.5$')
    legend(ax,'lower left')
    if T==10000:
        zoom=ax.inset_axes([.50,.22,.44,.25])
        for j,N in enumerate([2,5]):
            g=df[(df.N==N)&(df.T_train==T)].sort_values('complexity_population')
            zoom.plot(g.complexity_population,g.SR,color=COLORS[j],lw=1.)
        zoom.axhline(STAR,color=GRAY,ls='--',lw=.7)
        zoom.set_xlim(250,1000);zoom.set_ylim(3.44,3.467);zoom.set_xticks([250,1000]);zoom.set_yticks([3.44,3.46])
        zoom.tick_params(labelsize=6.5,length=2);zoom.set_title('Near the optimum',fontsize=7,pad=3)
        zoom.spines[['top','right']].set_visible(False)
save(fig,'sim_04_sharpe_complexity.png')
