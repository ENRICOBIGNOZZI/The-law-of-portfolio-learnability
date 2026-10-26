"""Fresh replication in a NEW directory; delivered results are never overwritten."""
import argparse,os,shutil,subprocess,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
CORE=['simulations.py','simulation_numerics.py','population_evaluation.py','kernels.py',
      'performance.py','empirical_config.py']
TESTS=['experiment_common.py','calibrate_kernel.py','paper_numerics.py',
       'check_parameter_regimes.py','confirm_parameter_regimes.py','check_parameter_evaluation.py',
       'refine_parameter_evaluation.py','complete_paper_profiles.py']
STEPS=['check_parameter_regimes.py','confirm_parameter_regimes.py','check_parameter_evaluation.py',
       'refine_parameter_evaluation.py','complete_paper_profiles.py']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True,help='New directory, which must not already exist.')
    args=parser.parse_args();out=args.output.resolve()
    if out.exists():parser.error('Output already exists; choose a new directory.')
    (out/'plot_simulations/test').mkdir(parents=True)
    (out/'results_simulations').mkdir()
    for name in CORE:shutil.copy2(ROOT/name,out/name)
    for name in TESTS:shutil.copy2(ROOT/'plot_simulations/test'/name,out/'plot_simulations/test'/name)
    for src in list((ROOT/'plot_simulations').glob('Plot simulations*.py'))+[ROOT/'plot_simulations/paper_style.py']:
        shutil.copy2(src,out/'plot_simulations'/src.name)
    env=os.environ.copy();env.setdefault('NUMBA_NUM_THREADS','4')
    for name in STEPS:
        subprocess.run([sys.executable,'-u',str(out/'plot_simulations/test'/name)],cwd=out,env=env,check=True)
    for script in sorted((out/'plot_simulations').glob('Plot simulations*.py')):
        subprocess.run([sys.executable,str(script)],cwd=out,env=env,check=True)
    print('Fresh numerical results and four figures:',out)

if __name__=='__main__':main()
