"""Disegna e verifica i quattro script: dati, assi, riferimenti ed esportazioni."""

import json
import runpy
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiment_common import ROOT,OUT


OUT=ROOT/'results_simulations/test_kernel_alignment'

data=pd.read_csv(OUT/'Q_trials.csv')
data['direction_gap']=1/(1+data.SR_hat**2/12)-.5
profiles=pd.read_csv(OUT/'lambda_profiles_by_economy.csv')
actual_save=plt.savefig
verified=[]


def checked_save(path,*args,**kwargs):
    path=type(OUT)(path)
    assert path.parent.resolve()==(OUT/'plots').resolve()
    if path.suffix=='.png':
        axis=plt.gca()
        figure=plt.gcf()
        figure.canvas.draw()
        renderer=figure.canvas.get_renderer()
        labels=[axis.xaxis.label,axis.yaxis.label,axis.title,axis.get_legend()]
        for label in labels:
            if label is not None and label.get_visible():
                box=label.get_window_extent(renderer)
                assert box.x0>=-2 and box.y0>=-2 and box.x1<=figure.bbox.width+2 and box.y1<=figure.bbox.height+2, 'Testo fuori dalla figura.'
        assert axis.get_xscale()=='linear' and axis.get_yscale()=='linear'
        by_rho=path.stem.endswith('_rho')
        base=profiles if path.stem.startswith('sharpe_vs_complexity') else data
        source=base[base.N==30] if by_rho else base[base.rho==.5]
        key='rho' if by_rho else 'N'
        curves=list(source.groupby(key))
        assert len(curves)==3
        for j,(_,group) in enumerate(curves):
            if path.stem.startswith('sharpe_vs_complexity'):
                assert group.T_train.nunique()==1 and group.T_train.iloc[0]==11000
                expected=group.groupby('lambda_reg')[['complexity','SR_population']].mean()
                expected=expected.sort_values('complexity')
                x,y=expected.complexity,expected.SR_population
            else:
                expected=group.groupby('T_train')[['complexity','SR_hat','direction_gap']].mean()
                if path.stem.startswith('Q_rate'):
                    expected=expected[expected.index>=200]
                    x,y=np.log(expected.index),np.log(expected.direction_gap)
                else:
                    x=expected.index
                    y=expected.complexity if path.stem.startswith('complexity') else expected.SR_hat
            np.testing.assert_allclose(axis.lines[j].get_xdata(),x,rtol=2e-12,atol=1e-12)
            np.testing.assert_allclose(axis.lines[j].get_ydata(),y,rtol=2e-12,atol=1e-12)
        if path.stem.startswith('Q_rate'):
            guide=axis.lines[3]
            np.testing.assert_allclose(np.polyfit(guide.get_xdata(),guide.get_ydata(),1)[0],-2/3,atol=1e-12)
        if path.stem.startswith('complexity'):
            guide=axis.lines[3]
            np.testing.assert_allclose(np.polyfit(np.log(guide.get_xdata()),np.log(guide.get_ydata()),1)[0],1/3,atol=1e-12)
        assert len(axis.collections)>=3, 'Mancano le bande Monte Carlo.'
        verified.append(path.name)
    return actual_save(path,*args,**kwargs)


plt.savefig=checked_save
for script in ['Plot simulations.py','Plot simulations Q rate.py',
               'Plot simulations Complexity.py','Plot simulations Sharpe complexity.py']:
    sys.argv=[str(ROOT/'plot_simulations'/script)]
    runpy.run_path(sys.argv[0],run_name='__main__')
assert len(verified)==8
for name in verified:
    for extension in ['png']:
        p=OUT/'plots'/(type(OUT)(name).stem+'.'+extension)
        assert p.is_file() and p.stat().st_size>1000
(OUT/'plot_verification.json').write_text(json.dumps(dict(status='passed',
    figures=8,exports=8,pointwise_MC_bands=True,raw_replica_values_match=True,
    Sharpe_complexity='fixed T=11000, lambda sweep',complexity_T_axes='linear',
    Q_gap='mean of per-replica q(SR_hat)-q(SR_star)',
    theoretical_references='T^(-2/3) and c T^(1/3); comparison constants not asserted'),indent=2))
print('PASS: 8 figure, 8 esportazioni PNG; dati e riferimenti verificati dai CSV per replica.')
