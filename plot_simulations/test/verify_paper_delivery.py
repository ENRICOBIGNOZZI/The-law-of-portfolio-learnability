"""Semantic figure/data checks for the compact manuscript, including actual artists."""
import sys,json,hashlib,runpy
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import paper_style as style
from PIL import Image


def close(a,b):np.testing.assert_allclose(a,b,rtol=2e-10,atol=2e-12)


def main():
    data=style.DATA;paper=style.PAPER
    raw=pd.read_csv(data/'confirmation_trials.csv')
    summary=pd.read_csv(data/'summary.csv')
    selected=summary[(summary.gamma==1)&summary.rho.isin([0,.5,.95])]
    for key,g in selected.groupby(['case','rho']):
        source=raw[(raw['case']==key[0])&(raw.rho==key[1])]
        seeds=sorted(source.seed.unique());times=sorted(g.T_train)
        rng=np.random.default_rng(97144)
        weights=rng.multinomial(24,np.ones(24)/24,size=2000)/24
        for metric in ['SR','SR_gap','loss','complexity']:
            table=source.pivot(index='seed',columns='T_train',values=metric).reindex(index=seeds,columns=times)
            assert table.shape==(24,9)
            close(table.mean(0),g.sort_values('T_train')[metric])
            limits=np.quantile(weights@table.to_numpy(),[.025,.975],axis=0)
            close(limits[0],g.sort_values('T_train')[metric+'_lower'])
            close(limits[1],g.sort_values('T_train')[metric+'_upper'])
    pop=pd.read_csv(data/'population_complexity.csv')
    profiles=pd.read_csv(data/'profile_summary.csv')
    profile_raw=pd.read_csv(data/'profile_trials.csv')
    for N in [2,5]:
        eigen=pd.read_csv(data/f'population_spectrum_N{N}.csv').eigenvalue.to_numpy()
        assert len(eigen)==999 and np.all(eigen>=0)
        for r in pop[pop.N==N].itertuples():
            close(r.complexity_population,np.sum(eigen/(eigen+r.lambda_reg)))
        for r in profiles[profiles.N==N].itertuples():
            close(r.complexity_population,np.sum(eigen/(eigen+r.lambda_reg)))
    for key,g in profile_raw.groupby(['N','T_train']):
        table=g.pivot(index='seed',columns='lambda_reg',values='SR').sort_index()
        assert table.shape==(24,46)
        rng=np.random.default_rng(97144);weights=rng.multinomial(24,np.ones(24)/24,size=2000)/24
        mean=profiles[(profiles.N==key[0])&(profiles.T_train==key[1])].sort_values('lambda_reg')
        close(table.mean(0),mean.SR)
        limits=np.quantile(weights@table.to_numpy(),[.025,.975],axis=0)
        close(limits[0],mean.SR_lower);close(limits[1],mean.SR_upper)
    snapshots={}
    def capture(fig,name):
        fig.canvas.draw()
        snapshots[name]=fig
    original_save=style.save;style.save=capture
    scripts=sorted((style.ROOT/'plot_simulations').glob('Plot simulations*.py'))
    assert len(scripts)==4
    for script in scripts:runpy.run_path(str(script),run_name='__main__')
    style.save=original_save
    expected=['sim_01_sharpe.png','sim_02_rates.png','sim_03_complexity.png','sim_04_sharpe_complexity.png']
    assert sorted(snapshots)==expected
    for name,fig in snapshots.items():
        assert len(fig.axes)==2
        for ax in fig.axes:
            legend=ax.get_legend();renderer=fig.canvas.get_renderer()
            lb=legend.get_window_extent(renderer);ab=ax.get_window_extent(renderer)
            assert lb.x0>=ab.x0 and lb.x1<=ab.x1 and lb.y0>=ab.y0 and lb.y1<=ab.y1,(name,'legend outside')
            for text in [ax.xaxis.label,ax.yaxis.label]+list(ax.texts):
                box=text.get_window_extent(renderer)
                assert box.x0>=-1 and box.x1<=fig.bbox.x1+1 and box.y0>=-1 and box.y1<=fig.bbox.y1+1,(name,'clipped text')
    # Inspect the actual plotted series, not only the CSVs.
    fig=snapshots['sim_01_sharpe.png']
    for ax,groups in zip(fig.axes,[[(2,.5),(5,.5)],[(5,0),(5,.5),(5,.95)]]):
        for line,(N,rho) in zip(ax.lines,groups):
            g=selected[(selected.N==N)&(selected.rho==rho)].sort_values('T_train')
            close(line.get_xdata(),g.T_train);close(line.get_ydata(),g.SR)
        close(ax.lines[-1].get_ydata(),[np.sqrt(12)]*2)
    for ax,metric in zip(snapshots['sim_02_rates.png'].axes,['loss','SR_gap']):
        assert ax.get_xscale()==ax.get_yscale()=='log'
        for line,rho in zip(ax.lines,[0,.5,.95]):
            g=selected[(selected.N==5)&(selected.rho==rho)].sort_values('T_train')
            close(line.get_xdata(),g.T_train);close(line.get_ydata(),g[metric])
        line=ax.lines[-1];close(np.diff(np.log(line.get_ydata()))/np.diff(np.log(line.get_xdata())),[-2/3])
    for ax,N in zip(snapshots['sim_03_complexity.png'].axes,[2,5]):
        assert ax.get_xscale()==ax.get_yscale()=='linear'
        g=selected[(selected.N==N)&(selected.rho==.5)].sort_values('T_train')
        close(ax.lines[0].get_ydata(),g.complexity)
        close(ax.lines[1].get_ydata(),pop[pop.N==N].sort_values('T_train').complexity_population)
        line=ax.lines[2];close(np.diff(np.log(line.get_ydata()))/np.diff(np.log(line.get_xdata())),np.ones(199)/3)
    for ax,T in zip(snapshots['sim_04_sharpe_complexity.png'].axes,[200,10000]):
        for line,N in zip(ax.lines,[2,5]):
            g=profiles[(profiles.N==N)&(profiles.T_train==T)].sort_values('complexity_population')
            close(line.get_xdata(),g.complexity_population);close(line.get_ydata(),g.SR)
    for name in expected:
        with Image.open(style.FIGURES/name) as im:
            assert im.format=='PNG' and im.width>=3000 and im.height>=1300
            assert abs(im.info['dpi'][0]-450)<1
    tex=(paper/'main.tex').read_text()
    a=tex.index('% SIMULATIONS_SECTION_BEGIN');b=tex.index('% SIMULATIONS_SECTION_END')
    section=tex[a:b]
    assert b<tex.index('\\appendix')
    assert section.count('\\begin{figure}')==4 and '\\appendix' not in section
    assert all(name in section for name in expected)
    assert not any(x in section for x in ['TODO','??','0.995','gamma=2'])
    protected=json.loads((data/'confirmation_config.json').read_text())['main_source_sha256']
    assert all(hashlib.sha256((style.ROOT/name).read_bytes()).hexdigest()==digest for name,digest in protected.items())
    report=dict(status='passed',figures=4,panels=8,PNG_dpi=450,main_text_only=True,
        source_replications=24,training_sizes=[20,50,100,200,450,1000,2200,5000,10000],
        means_and_bootstrap_intervals_recomputed=True,actual_plot_artists_checked=True,
        population_complexity_checked_against_spectrum=True,production_sources_unchanged=True,
        profile_T=[200,10000],old_simulation_appendix_removed=True)
    (paper/'simulation_verification.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    for fig in snapshots.values():style.plt.close(fig)

if __name__=='__main__':main()
