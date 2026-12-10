"""Run one notebook in a fresh kernel and save its actual outputs."""
import os
import sys
from pathlib import Path
import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parent
path = Path(sys.argv[1]).resolve()
notebook = nbformat.read(path, as_version=4)
os.environ['MPLBACKEND'] = 'module://matplotlib_inline.backend_inline'
client = NotebookClient(notebook, timeout=900, kernel_name='python3', resources={'metadata': {'path': str(root)}})
client.execute()
nbformat.write(notebook, path)
print(f'PASSED: {path.name}', flush=True)
