"""Pacchetto finale: dati, figure PNG, plot e provenienza verificata."""

import hashlib
import importlib.metadata
import json
import platform
import zipfile

from experiment_common import ROOT

OUT=ROOT/'results_simulations/test_kernel_alignment'


def put(name,text):
    temporary=OUT/(name+'.tmp')
    temporary.write_text(text)
    temporary.replace(OUT/name)


def main():
    required={'run_status.json':'complete','statistics_verification.json':'passed',
              'plot_verification.json':'passed','solver_verification.json':'passed',
              'quadrature_verification.json':'completed'}
    for name,status in required.items():
        assert json.loads((OUT/name).read_text())['status']==status,(name,status)
    protected=json.loads((OUT/'protected_hashes.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in protected.items())
    scripts=sorted((ROOT/'plot_simulations').glob('Plot simulations*.py'))
    figures=sorted(p for p in (OUT/'plots').rglob('*') if p.suffix in ['.png'])
    assert len(scripts)==4 and len(figures)==35
    noise=ROOT/'results_simulations/test_noise_sensitivity'
    assert json.loads((noise/'config.json').read_text())['status']=='complete'
    assert json.loads((noise/'plot_verification.json').read_text())['status']=='passed'
    noise_outputs=[p for p in noise.iterdir() if p.is_file() and p.suffix in ['.csv','.json','.txt']]
    noise_figures=sorted((noise/'plots').glob('*.png'))
    assert len(noise_figures)==2
    environment={'python':platform.python_version(),'platform':platform.platform(),
        'packages':{p:importlib.metadata.version(p) for p in
                    ['numpy','pandas','scipy','numba','matplotlib','threadpoolctl']}}
    put('environment.json',json.dumps(environment,indent=2))
    put('requirements.txt','\n'.join(p+'=='+v for p,v in environment['packages'].items())+'\n')
    put('README.txt',
        'Figure e dati per il paper. Estrarre mantenendo la struttura delle cartelle.\n'
        'I quattro script in plot_simulations leggono i CSV e non avviano simulazioni.\n'
        'Esempio: python3 "plot_simulations/Plot simulations Sharpe rate.py"\n'
        '37 PNG a 300 dpi: 10 confronti, 25 figure singole e 2 diagnostici sul rumore. Figure singole nella sottocartella plots/singoli.\n'
        'Nei grafici T arriva a 10.000; i profili Sharpe-complexity tengono T=10.000 fisso.\n'
        'I rate mostrano SR(W*)-SR(W_hat) e Q(W_hat)-Q(W*) su assi logaritmici, in figure distinte.\n'
        'paper_results.tex contiene metodi, tabella e didascalie da includere nel paper.\n'
        'diagnosis_and_methods.txt descrive calibrazione, controlli e riproduzione completa.\n'
        'N=100 resta un controllo del regime finito; le figure principali usano N=10,15,30.\n'
        'I punti del rate partono da T=20; riferimento dai piloti esteso anche ai piccoli T.\n'
        'La finestra principale delle pendenze e fissata a T=5000..54000.\n')
    outputs=[p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.csv','.json','.tex','.txt'] and p.name!='manifest.json']
    style=ROOT/'plot_simulations/plot_style.py'
    sources=scripts+[style]+sorted((ROOT/'plot_simulations/test').glob('*.py'))
    manifest=dict(status='complete',figures=37,exports=37,primary_figures=35,sensitivity_figures=2,plot_scripts=4,comparisons=10,single_figures=25,T_max_displayed=10000,
        primary_economies=[[10,.5],[15,.5],[30,0],[30,.5],[30,.95]],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        result_sha256={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs+figures},
        sensitivity_result_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in noise_outputs+noise_figures},
        protected_files_unchanged=True,visual_review='comparison figures and single-figure contact sheets; layout verified on 35 primary PNGs; both noise-sensitivity figures visually inspected',
        format='data and plot reproduction bundle; full training sources remain in shared workspace')
    put('manifest.json',json.dumps(manifest,indent=2))
    archive=OUT/'paper_figures_and_results.zip'
    temporary=archive.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
        for p in outputs+figures+noise_outputs+noise_figures+[OUT/'manifest.json']+scripts+[style,ROOT/'plot_simulations/test/plot_noise_comparison.py']:
            z.write(p,str(p.relative_to(ROOT)))
    temporary.replace(archive)
    print(f'Pacchetto pronto: {archive} ({archive.stat().st_size/1e6:.2f} MB)')


if __name__=='__main__':
    main()
