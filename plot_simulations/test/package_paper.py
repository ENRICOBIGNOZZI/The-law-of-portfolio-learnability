"""Package current manuscript, final PNGs, numeric evidence and reproducible code."""
import argparse,hashlib,importlib.metadata,json,platform,zipfile
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from paper_style import ROOT,PAPER,DATA

CORE=['simulations.py','simulation_numerics.py','population_evaluation.py','kernels.py','performance.py','empirical_config.py']
TESTS=['experiment_common.py','calibrate_kernel.py','paper_numerics.py','check_parameter_regimes.py',
       'confirm_parameter_regimes.py','check_parameter_evaluation.py','refine_parameter_evaluation.py',
       'complete_paper_profiles.py','verify_paper_delivery.py','reproduce_paper.py']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,
        default=ROOT/'results_simulations/paper_figures_and_results.zip')
    args=parser.parse_args()
    assert json.loads((PAPER/'simulation_verification.json').read_text())['status']=='passed'
    build=json.loads((PAPER/'manuscript_build.json').read_text())
    assert build['status']=='passed' and not build['visual_review_pending']
    for name,digest in build['figure_sha256'].items():
        assert hashlib.sha256((PAPER/'simulations_figures'/name).read_bytes()).hexdigest()==digest
    assert json.loads((DATA/'profile_config.json').read_text())['status']=='complete'
    files={}
    for p in list(PAPER.glob('*.tex'))+list(PAPER.glob('*.bib'))+[PAPER/'README.txt']:
        files[p.name]=p.read_bytes()
    for folder in ['figures','simulations_figures']:
        for p in (PAPER/folder).glob('*.png'):files[f'{folder}/{p.name}']=p.read_bytes()
    for name in ['source_provenance.json','typesetting_repairs.json','simulation_verification.json','manuscript_build.json']:
        files['provenance/'+name]=(PAPER/name).read_bytes()
    for p in DATA.iterdir():
        if p.is_file() and p.suffix in ['.csv','.json']:
            files['results_simulations/test_parameter_regimes/'+p.name]=p.read_bytes()
    for name in CORE:files[name]=(ROOT/name).read_bytes()
    sources=list((ROOT/'plot_simulations').glob('Plot simulations*.py'))+[ROOT/'plot_simulations/paper_style.py']
    sources += [ROOT/'plot_simulations/test'/name for name in TESTS]
    for p in sources:files[str(p.relative_to(ROOT))]=p.read_bytes()
    packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scipy','numba','matplotlib','threadpoolctl','Pillow']}
    files['requirements.txt']=(''.join(f'{p}=={v}\n' for p,v in packages.items())).encode()
    files['provenance/environment.json']=json.dumps(dict(python=platform.python_version(),platform=platform.platform(),packages=packages),indent=2).encode()
    manifest=dict(status='complete',main='main.tex',figures=4,PNG_only=True,no_simulation_appendix=True,
        design='positive exponential loading, gamma=1, N=2/5, rho=0/.5/.95',
        production_sources_unchanged=True,
        files={name:hashlib.sha256(content).hexdigest() for name,content in sorted(files.items())})
    files['MANIFEST.json']=json.dumps(manifest,indent=2).encode()
    args.output.parent.mkdir(exist_ok=True,parents=True)
    temp=args.output.with_suffix('.tmp.zip')
    with zipfile.ZipFile(temp,'w',zipfile.ZIP_DEFLATED) as z:
        for name,content in sorted(files.items()):z.writestr(name,content)
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for name,digest in manifest['files'].items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
        assert len([n for n in z.namelist() if n.startswith('simulations_figures/')])==4
        assert not any(n.endswith(('.pdf','.aux','.log','.pyc')) for n in z.namelist())
    temp.replace(args.output)
    print(f'{args.output}: {len(files)} members, {args.output.stat().st_size/1e6:.2f} MB',flush=True)

if __name__=='__main__':main()
