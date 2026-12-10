"""Export the first two notebooks to ordinary Python scripts."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    pairs = [('01_data_audit.ipynb', 'data_cleaning.py'),
             ('02_customer_segmentation.ipynb', 'segmentation.py')]
    for notebook_name, script_name in pairs:
        notebook = json.loads((ROOT / 'notebooks' / notebook_name).read_text())
        lines = ['# Generated from ' + notebook_name + '; edit the notebook, then regenerate.',
                 'from IPython.display import display', 'import os', 'from pathlib import Path',
                 'os.chdir(Path(__file__).resolve().parents[1])', '']
        for number, cell in enumerate(notebook['cells'], 1):
            if cell['cell_type'] == 'code':
                lines += [f'# Notebook cell {number}', ''.join(cell['source']), '']
        (ROOT / 'src' / script_name).write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
