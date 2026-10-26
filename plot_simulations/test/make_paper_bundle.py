"""Pacchetto finale: dati, figure PNG, plot e provenienza verificata."""

import hashlib
import importlib.metadata
import json
import platform
import zipfile

from experiment_common import ROOT

OUT=ROOT/'results_simulations/test_kernel_alignment'


def main():
    required={'run_status.json':'complete','statistics_verification.json':'passed',
              'plot_verification.json':'passed','solver_verification.json':'passed',
              'quadrature_verification.json':'completed'}
    for name,status in required.items():
        assert json.loads((OUT/name).read_text())['status']==status,(name,status)
    protected=json.loads((OUT/'protected_hashes.json').read_text())
    assert all(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==sha for p,sha in protected.items())
    scripts=sorted((ROOT/'plot_simulations').glob('Plot simulations*.py'))
    figures=sorted(p for p in (OUT/'plots').glob('*') if p.suffix in ['.png'])
    assert len(scripts)==4 and len(figures)==8
    environment={'python':platform.python_version(),'platform':platform.platform(),
        'packages':{p:importlib.metadata.version(p) for p in
                    ['numpy','pandas','scipy','numba','matplotlib','threadpoolctl']}}
    (OUT/'environment.json').write_text(json.dumps(environment,indent=2))
    (OUT/'requirements.txt').write_text('\n'.join(p+'=='+v for p,v in environment['packages'].items())+'\n')
    (OUT/'README.txt').write_text(
        'Figure e dati per il paper. Estrarre mantenendo la struttura delle cartelle.\n'
        'I quattro script in plot_simulations leggono i CSV e non avviano simulazioni.\n'
        'Esempio: python3 "plot_simulations/Plot simulations Q rate.py"\n'
        'I grafici sono disponibili solo in PNG a 300 dpi.\n'
        'paper_results.tex contiene metodi, tabella e didascalie da includere nel paper.\n'
        'diagnosis_and_methods.txt descrive calibrazione, controlli e riproduzione completa.\n'
        'N=100 resta un controllo del regime finito; le figure principali usano N=10,15,30.\n'
        'I punti del rate partono da T=200; il riferimento asintotico dai T dei piloti (1500).\n'
        'La finestra principale delle pendenze e fissata a T=5000..54000.\n')
    outputs=[p for p in OUT.iterdir() if p.is_file() and p.suffix in ['.csv','.json','.tex','.txt'] and p.name!='manifest.json']
    sources=scripts+sorted((ROOT/'plot_simulations/test').glob('*.py'))
    manifest=dict(status='complete',figures=8,exports=8,plot_scripts=4,
        primary_economies=[[10,.5],[15,.5],[30,0],[30,.5],[30,.95]],
        source_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        result_sha256={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in outputs+figures},
        protected_files_unchanged=True,visual_review='8 PNG figures',
        format='data and plot reproduction bundle; full training sources remain in shared workspace')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
    archive=OUT/'paper_figures_and_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in outputs+figures+[OUT/'manifest.json']+scripts:
            z.write(p,str(p.relative_to(ROOT)))
    print(f'Pacchetto pronto: {archive} ({archive.stat().st_size/1e6:.2f} MB)')


if __name__=='__main__':
    main()
