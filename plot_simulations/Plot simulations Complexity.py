"""Figure 3: empirical and population effective complexity on linear axes."""
from paper_style import *

df=pd.read_csv(DATA/'summary.csv')
pop=pd.read_csv(DATA/'population_complexity.csv')
fig,axes=canvas(2.95)
for ax,N,letter in zip(axes,[2,5],['a','b']):
    g=df[(df.N==N)&(df.rho==.5)&(df.gamma==1)].sort_values('T_train')
    p=pop[pop.N==N].sort_values('T_train')
    curve(ax,g,'complexity',BLUE,'Empirical')
    ax.plot(p.T_train,p.complexity_population,color=ORANGE,lw=1.5,label='Population')
    level=float(p.loc[p.T_train==1000,'complexity_population'].iloc[0])
    t=np.linspace(20,10000,200)
    ax.plot(t,level*(t/1000)**(1/3),color=GRAY,ls=':',lw=1.4,label=r'$T^{1/3}$ reference')
    time_axis(ax);ax.set_ylim(0,260);ax.set_ylabel(r'Effective complexity, $\mathcal{C}$')
    panel(ax,rf'({letter}) $N={N},\ \rho=0.5$');legend(ax,'lower right')
save(fig,'sim_03_complexity.png')
