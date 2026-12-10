"""Rebuild all deliverables from the five source CSV files."""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = os.environ.copy()
for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:
    ENV[name] = '2'
ENV['MPLBACKEND'] = 'Agg'

def run(*args):
    subprocess.run([sys.executable, *args], cwd=ROOT, env=ENV, check=True)

if __name__ == '__main__':
    for notebook in sorted((ROOT / 'notebooks').glob('*.ipynb')):
        run('run_notebook.py', str(notebook))
    run('src/export_analysis_scripts.py')
    run('src/prepare_delivery.py')
    run('src/build_reports.py')
    print('All five phases and delivery checks completed.')
