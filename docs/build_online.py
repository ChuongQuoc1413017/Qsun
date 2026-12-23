# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 24, 2026

Build Qsun Online: the page of docs/online that runs Qsun in the browser, without installation
    website : docs/conf.py calls build_online() after every Sphinx build, the page is <website>/online/
    locally : python docs/build_online.py                                 (from the repository root, no Sphinx needed)
              python -m http.server 8000 -d docs/_build/html              then open http://localhost:8000/online/
The package is zipped from the source folder at every build, so the page always runs the current version of Qsun
"""
import hashlib
import io
import json
import os
import re
import shutil
import zipfile

DOCS = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(DOCS)
SOURCE = os.path.join(DOCS, 'online')

def package_zip():
    """the Python files of Qsun in a zip archive (bytes); the same source always gives the same bytes"""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        for folder, folders, files in os.walk(os.path.join(ROOT, 'Qsun')):
            folders[:] = sorted(f for f in folders if not f.startswith('.') and f != '__pycache__')
            for name in sorted(files):
                if name.endswith('.py'):
                    path = os.path.join(folder, name)
                    entry = zipfile.ZipInfo(os.path.relpath(path, ROOT).replace(os.sep, '/'))      # fixed date
                    entry.compress_type = zipfile.ZIP_DEFLATED
                    with open(path, 'rb') as f:
                        archive.writestr(entry, f.read())
    return buffer.getvalue()

def examples():
    """list of {'id', 'title', 'about', 'code'}: the two first lines of an example are its title and its description"""
    out = []
    folder = os.path.join(SOURCE, 'examples')
    for name in sorted(os.listdir(folder)):
        if name.endswith('.py'):
            with open(os.path.join(folder, name), encoding='utf-8') as f:
                title, about, code = f.read().split('\n', 2)
            out.append({'id': name[3:-3], 'title': title.removeprefix('# title: '), 'about': about.removeprefix('# about: '),
                        'code': code})
    return out

NOTEBOOKS = [('Tutorial_Qsun', 'Tutorial'), ('Quantum_Algorithms_Qsun', 'Quantum algorithms'), ('VQE_Ising_Qsun', 'VQE for the Ising model'),
             ('Quantum_Encoding_Qsun', 'Data encoding'), ('Quantum_Optimization_Qsun', 'Optimization'),
             ('Quantum_Optimization_Recent_Qsun', 'Optimization: recent methods'), ('Quantum_ML_Qsun', 'Machine learning'),
             ('Quantum_ML_Recent_Qsun', 'Machine learning: recent methods'), ('Quantum_Finance_Qsun', 'Finance'),
             ('Quantum_Finance_Recent_Qsun', 'Finance: recent methods'), ('Quantum_Finance_Advanced_Qsun', 'Finance: advanced models'),
             ('Quantum_Physics_Qsun', 'Physics'), ('Quantum_Network_Qsun', 'Quantum networks'),
             ('Quantum_Analysis_Qsun', 'Analysis of algorithms'), ('Quantum_Verification_Qsun', 'Verification')]
# Comparison_Qsun is left out: it needs Qiskit, PennyLane, Cirq and Qulacs, which do not run in the browser

def copy_notebooks(out):
    """the example notebooks without their stored outputs, their images and data files; returns [{'id', 'title', 'files'}, ...]"""
    os.makedirs(out)
    listing = []
    for name, title in NOTEBOOKS:
        with open(os.path.join(ROOT, 'examples', name + '.ipynb'), encoding='utf-8') as f:
            notebook = json.load(f)
        cells = [{'cell_type': c['cell_type'], 'source': ''.join(c['source'])} for c in notebook['cells']]
        with open(os.path.join(out, name + '.ipynb'), 'w', encoding='utf-8') as f:
            json.dump({'cells': cells, 'metadata': {}, 'nbformat': 4, 'nbformat_minor': 4}, f)
        text = '\n'.join(c['source'] for c in cells)
        for image in set(re.findall(r'!\[[^\]]*\]\(([\w.-]+)\)', text)):
            shutil.copy(os.path.join(ROOT, 'examples', image), out)
        files = sorted(set(re.findall(r'[\w-]+\.csv', text)) & set(os.listdir(os.path.join(ROOT, 'examples'))))
        for data in files:
            shutil.copy(os.path.join(ROOT, 'examples', data), out)
        listing.append({'id': name, 'title': title, 'files': files})
    return listing

def build_online(html):
    """write the page in the folder html/online"""
    out = os.path.join(html, 'online')
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(SOURCE, out, ignore=shutil.ignore_patterns('examples', '__pycache__', '.*'))
    shutil.copy(os.path.join(DOCS, '_static', 'logo.svg'), out)
    data = package_zip()
    archive = f'qsun-{hashlib.sha256(data).hexdigest()[:12]}.zip'          # a new name for a new version: no old copy in the cache
    with open(os.path.join(out, archive), 'wb') as f:
        f.write(data)
    with open(os.path.join(ROOT, 'Qsun', '__init__.py'), encoding='utf-8') as f:
        version = re.search(r"__version__\s*=\s*['\"](.+?)['\"]", f.read()).group(1)
    notebooks = copy_notebooks(os.path.join(out, 'notebooks'))
    with open(os.path.join(out, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({'version': version, 'package': archive, 'examples': examples(), 'notebooks': notebooks}, f)
    return out

if __name__ == '__main__':
    print(build_online(os.path.join(DOCS, '_build', 'html')))
