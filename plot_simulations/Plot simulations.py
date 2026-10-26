"""Figure 1: learning curves, N and rho; stationary population test Sharpe."""
from paper_style import *

df=pd.read_csv(DATA/'summary.csv')
fig,axes=canvas(3.05)
sets=[[(rf'$N={N}$',df[(df.N==N)&(df.rho==.5)&(df.gamma==1)]) for N in [2,5]],
      [(rf'$\rho={rho:g}$',df[(df.N==5)&(df.rho==rho)&(df.gamma==1)]) for rho in [0,.5,.95]]]
for ax,curves,title in zip(axes,sets,[r'(a) Breadth, $\rho=0.5$',r'(b) Persistence, $N=5$']):
    zoom=ax.inset_axes([.13,.18,.44,.25])
    for j,(label,g) in enumerate(curves):
        curve(ax,g,'SR',COLORS[j],label,MARKERS[j])
        early=g[g.T_train<=1000].sort_values('T_train')
        zoom.plot(early.T_train,early.SR,color=COLORS[j],marker=MARKERS[j],ms=2.3,lw=1.05,markerfacecolor='white',markeredgewidth=.7)
        zoom.fill_between(early.T_train,early.SR_lower,early.SR_upper,color=COLORS[j],alpha=BAND_ALPHA,lw=0)
    ax.axhline(STAR,color=GRAY,ls='--',lw=1.1,label=r'$SR(W^\star)$')
    time_axis(ax);ax.set_ylim(1.35,3.92);ax.set_ylabel(r'$SR(\widehat W)$')
    zoom.set_xlim(0,1020);zoom.set_xticks([0,500,1000]);zoom.tick_params(labelsize=6.5,length=2)
    zoom.set_title(r'$T\leq1{,}000$',fontsize=7,pad=3)
    zoom.spines[['top','right']].set_visible(False)
    panel(ax,title);legend(ax,'lower right')
save(fig,'sim_01_sharpe.png')
