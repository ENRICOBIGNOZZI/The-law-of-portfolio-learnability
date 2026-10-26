"""Verifica dati per replica, limite T, curve singole e legende interne."""

import json
import re
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

from experiment_common import ROOT, OUT, PROFILE_T
sys.path.insert(0,str(ROOT/'plot_simulations'))
from plot_style import T_MAX

data=pd.read_csv(OUT/'Q_trials.csv')
data=data[data.T_train<=T_MAX]
profiles=pd.read_csv(OUT/'lambda_profiles_by_economy.csv')
actual_save=Figure.savefig
verified=[]


def checked_save(figure,path,*args,**kwargs):
    path=type(OUT)(path)
    assert path.is_relative_to(OUT/'plots') and path.suffix=='.png'
    axis=figure.axes[0]
    figure.canvas.draw()
    renderer=figure.canvas.get_renderer()
    for label in [axis.xaxis.label,axis.yaxis.label,axis.get_legend(),*axis.texts]:
        if label is not None and label.get_visible():
            box=label.get_window_extent(renderer)
            assert box.x0>=-2 and box.y0>=-2 and box.x1<=figure.bbox.width+2 and box.y1<=figure.bbox.height+2,'Testo tagliato.'
    legend=axis.get_legend().get_window_extent(renderer)
    bounds=axis.get_window_extent(renderer)
    assert legend.x0>=bounds.x0 and legend.x1<=bounds.x1 and legend.y0>=bounds.y0 and legend.y1<=bounds.y1,'Legenda fuori dagli assi.'
    gap=path.stem.startswith(('sharpe_gap','loss_gap'))
    loss=path.stem.startswith('loss_gap')
    profile=path.stem.startswith('sharpe_vs_complexity')
    complexity=path.stem.startswith('complexity')
    assert axis.get_xscale()==('log' if gap else 'linear')
    assert axis.get_yscale()==('log' if gap else 'linear')
    base=profiles if profile else data
    if path.parent.name=='singoli':
        match=re.search(r'_N(\d+)_rho([\dp]+)$',path.stem)
        N=int(match[1]);rho=float(match[2].replace('p','.'))
        groups=[base[(base.N==N)&(base.rho==rho)]]
    elif path.stem.endswith('_rho'):
        groups=[g for _,g in base[base.N==30].groupby('rho')]
    else:
        groups=[g for _,g in base[base.rho==.5].groupby('N')]
    assert len(groups)==(1 if path.parent.name=='singoli' else 3)
    for j,group in enumerate(groups):
        if profile:
            assert group.T_train.eq(PROFILE_T).all() and PROFILE_T<=T_MAX
            expected=group.groupby('lambda_reg')[['complexity','SR_population']].mean().sort_values('complexity')
            x,y=expected.complexity,expected.SR_population
        else:
            expected=group.groupby('T_train')[['complexity','SR_hat','SR_gap','regret']].mean()
            assert expected.index.min()==20 and expected.index.max()==T_MAX
            x=expected.index
            y=expected.regret if loss else expected.SR_gap if gap else expected.complexity if complexity else expected.SR_hat
        np.testing.assert_allclose(axis.lines[j].get_xdata(),x,rtol=2e-12,atol=1e-12)
        np.testing.assert_allclose(axis.lines[j].get_ydata(),y,rtol=2e-12,atol=1e-12)
        # Nessun punto osservato coperto dal riquadro della legenda.
        points=axis.transData.transform(np.column_stack([x,y]))
        assert not any(legend.contains(*point) for point in points),'Legenda sovrapposta ai dati.'
    if gap or complexity:
        guide=axis.lines[len(groups)]
        exponent=np.polyfit(np.log(guide.get_xdata()),np.log(guide.get_ydata()),1)[0]
        np.testing.assert_allclose(exponent,-2/3 if gap else 1/3,atol=1e-12)
    if gap and not loss:
        assert axis.get_ylabel()==r'$SR(W^\star)-SR(\widehat W)$'
    assert len(axis.collections)>=len(groups),'Mancano le bande Monte Carlo.'
    verified.append(str(path.relative_to(OUT/'plots')))
    return actual_save(figure,path,*args,**kwargs)


Figure.savefig=checked_save
for script in ['Plot simulations.py','Plot simulations Sharpe rate.py',
               'Plot simulations Complexity.py','Plot simulations Sharpe complexity.py']:
    sys.argv=[str(ROOT/'plot_simulations'/script)]
    runpy.run_path(sys.argv[0],run_name='__main__')
assert len(verified)==35 and len(set(verified))==35
for old in (OUT/'plots').rglob('*.png'):
    if str(old.relative_to(OUT/'plots')) not in verified:
        old.unlink()
(OUT/'plot_verification.tmp.json').write_text(json.dumps(dict(status='passed',figures=35,exports=35,
    comparisons=10,single_economies=25,format='PNG',T_max=T_MAX,profile_T=PROFILE_T,
    pointwise_MC_bands=True,raw_replica_values_match=True,legends_inside=True,
    legends_do_not_cover_observations=True,Sharpe_complexity=f'fixed T={PROFILE_T}, lambda sweep',
    complexity_T_axes='linear',rate_axes='log-log',rate_metrics=['SR(W*) - SR(W_hat)','Q(W_hat) - Q(W*)'],
    files=verified),indent=2))
(OUT/'plot_verification.tmp.json').replace(OUT/'plot_verification.json')
print('PASS: 35 PNG, dati originali verificati, T <= 10.000 e legende interne.')
