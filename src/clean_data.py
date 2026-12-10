"""Run the standalone cleaning and data audit script."""
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, 'src/data_cleaning.py'], cwd=root, check=True)
