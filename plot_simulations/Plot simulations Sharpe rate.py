"""Figure 2: the two population errors, all T and standard persistence levels."""
from paper_style import *

df=pd.read_csv(DATA/'summary.csv')
df=df[(df.N==5)&(df.gamma==1)&df.rho.isin([0,.5,.95])]
fig,axes=canvas(3.0)
for ax,metric,title,label in zip(axes,['loss','SR_gap'],
    [r'(a) Portfolio loss, $N=5$',r'(b) Sharpe shortfall, $N=5$'],
    [r'$Q(\widehat W)-Q(W^\star)$',r'$SR(W^\star)-SR(\widehat W)$']):
    for j,(rho,g) in enumerate(df.groupby('rho')):
        curve(ax,g,metric,COLORS[j],rf'$\rho={rho:g}$',MARKERS[j])
    anchor=float(df[(df.rho==.5)&(df.T_train==200)][metric].iloc[0])
    t=np.array([20,10000])
    ax.plot(t,anchor*(t/200)**(-2/3),color=GRAY,ls='--',lw=1.2,label=r'$T^{-2/3}$ reference')
    ax.set_xscale('log');ax.set_yscale('log');ax.set_xlim(16,14000);ax.margins(y=.23)
    ax.set_xlabel(r'Training observations, $T$');ax.set_ylabel(label)
    panel(ax,title);legend(ax,'lower left')
save(fig,'sim_02_rates.png')
