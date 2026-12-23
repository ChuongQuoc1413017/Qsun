# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 24, 2026

Qsun Online (docs/online): the Python side of the page, its examples and its build
"""
import importlib.util
import json
import os
import zipfile
import numpy as np
import pytest

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'docs')

def _load(*path):
    spec = importlib.util.spec_from_file_location(path[-1][:-3], os.path.join(DOCS, *path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

runner, build = _load('online', 'runner.py'), _load('build_online.py')
EXAMPLES = build.examples()

def _circuit(n, ops, **options):
    return json.loads(runner.run_circuit(json.dumps({'n': n, 'ops': ops, **options})))

@pytest.mark.parametrize('example', EXAMPLES, ids=lambda e: e['id'])
def test_examples(example, capsys):
    pytest.importorskip('matplotlib')
    folder = os.getcwd()
    figures = []
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)                                 # an example writes a file
        try:
            status = runner.run_code(example['code'], figures.append)
        finally:
            os.chdir(folder)
    out, err = capsys.readouterr()
    assert status == 'ok', err
    assert out
    assert bool(figures) == ('plt.show' in example['code'] or '.draw(' in example['code'])

def test_composer_bell():
    out = _circuit(2, [['H', [0], None], ['CNOT', [0, 1], None]], shots=500, observable='xx')
    assert [r['state'] for r in out['rows']] == ['00', '01', '10', '11']
    assert np.allclose([r['probability'] for r in out['rows']], [0.5, 0, 0, 0.5])
    assert sum(r['count'] for r in out['rows']) == 500
    assert out['observable'] == pytest.approx(1)
    assert np.allclose(out['bloch'], 0)
    assert (out['gates'], out['depth']) == (2, 2)

def test_composer_noise():
    ops = [['H', [0], None], ['CNOT', [0, 1], None]]
    from Qsun.Qnoise import NoiseModel, density_matrix, depolarizing
    circuit = runner._build(2, ops)
    rho = density_matrix(circuit, NoiseModel().add_all_qubit_error(depolarizing(0.1), ['all']))
    out = _circuit(2, ops, noise=0.1, shots=100)
    assert out['fidelity'] == pytest.approx(rho.fidelity(circuit))
    assert out['rows'][0]['amplitude'] is None
    assert sum(r['count'] for r in out['rows']) == 100

def test_composer_gates():
    """every gate of the composer, and the limits"""
    n_qubits = {'CCNOT': 3, 'CSWAP': 3}
    angle = ('RX', 'RY', 'RZ', 'Phase', 'CPhase', 'CRX', 'CRY', 'CRZ')
    for name in runner.GATES:
        k = n_qubits.get(name, 2 if name in ('CNOT', 'SWAP', 'ISWAP', 'CPhase', 'CRX', 'CRY', 'CRZ') else 1)
        out = _circuit(3, [['H', [0], None], [name, list(range(k)), 0.3 if name in angle else None]])
        assert sum(r['probability'] for r in out['rows']) == pytest.approx(1)
    assert len(_circuit(10, [['H', [q], None] for q in range(10)])['rows']) == runner.MAX_ROWS
    assert 'observable_error' in _circuit(2, [], observable='X')
    for n, ops, options in [(11, [], {}), (7, [], {'noise': 0.1}), (1, [['eval', [0], None]], {})]:
        with pytest.raises(ValueError):
            _circuit(n, ops, **options)

def test_composer_noise_channels():
    """every noise of the menu against Qsun.Qnoise, and readout errors: they change the shots, not the state"""
    from Qsun import Qnoise
    ops = [['RY', [0], 1.1], ['CNOT', [0, 1], None], ['T', [1], None]]
    circuit = runner._build(2, ops)
    for name in runner.CHANNELS:
        rho = Qnoise.density_matrix(circuit, Qnoise.NoiseModel().add_all_qubit_error(getattr(Qnoise, name)(0.1), ['all']))
        out = _circuit(2, ops, noise=0.1, channel=name, observable='XX')
        assert np.allclose([r['probability'] for r in out['rows']], rho.probabilities())
        assert out['observable'] == pytest.approx(rho.expectation('XX'))
    out = _circuit(1, [], readout=0.2, shots=20000)
    assert out['rows'][0]['probability'] == pytest.approx(1)
    assert abs(out['rows'][1]['count']/20000 - 0.2) < 0.02                 # 7 standard deviations
    with pytest.raises(ValueError):
        _circuit(1, [], noise=0.1, channel='Qubit')

def test_frames():
    """the animation of every gate starts at the state before it, ends at the state after it and stays a pure state; its middle,
    applied twice, is the gate; the Bloch vectors agree with Qsun.Qmeas"""
    from Qsun.Qmeas import pauli_string_expectation
    n_qubits = {'CCNOT': 3, 'CSWAP': 3}
    angle = ('RX', 'RY', 'RZ', 'Phase', 'CPhase', 'CRX', 'CRY', 'CRZ')
    start = [[g, [q], 0.4 + 0.5*q] for q in range(3) for g in ('RY', 'RZ')] + [['CNOT', [0, 1], None], ['CRX', [1, 2], 0.8]]
    psi = np.asarray(runner._build(3, start).amplitude)
    for name in runner.GATES:
        k = n_qubits.get(name, 2 if name in ('CNOT', 'SWAP', 'ISWAP', 'CPhase', 'CRX', 'CRY', 'CRZ') else 1)
        gate = [name, [2, 0, 1][:k], 1.3 if name in angle else None]
        after = np.asarray(runner._build(3, start + [gate]).amplitude)
        assert np.allclose(runner._power(3, psi, *gate, 0), psi)
        assert np.allclose(runner._power(3, psi, *gate, 1), after)
        assert np.allclose(runner._power(3, runner._power(3, psi, *gate, 0.5), *gate, 0.5), after)
        ops = start + [gate]
        column = json.loads(runner.frames(json.dumps({'n': 3, 'ops': ops, 'cols': [0]*len(start) + [1], 'first': 1, 'last': 2})))[0]
        p = np.reshape(column['probability'], (column['count'], 8))
        a = np.reshape(column['amplitude'], (column['count'], 8, 2))
        assert column['count'] == 13 and np.allclose(p.sum(axis=1), 1, atol=1e-4)
        assert np.allclose(a[..., 0]**2 + a[..., 1]**2, p, atol=1e-4)
        assert np.allclose(p[0], np.abs(psi)**2, atol=1e-5) and np.allclose(p[-1], np.abs(after)**2, atol=1e-5)
        circuit = runner._build(3, ops)
        exact = [[pauli_string_expectation(circuit, 'I'*q + x + 'I'*(2 - q)) for x in 'XYZ'] for q in range(3)]
        assert np.allclose(np.reshape(column['bloch'], (-1, 3, 3))[-1], exact, atol=1e-4)

def test_frames_of_circuits():
    """a column with several gates, the parts of a long circuit, noise, a large angle and a large register"""
    ops, cols = [['H', [0], None], ['X', [1], None], ['CNOT', [0, 1], None], ['RX', [0], 40.0]], [0, 0, 1, 2]
    def frames(first, last, **options):
        return json.loads(runner.frames(json.dumps({'n': 2, 'ops': ops, 'cols': cols, 'first': first, 'last': last, **options})))
    whole = frames(0, 3)
    assert whole == frames(0, 1) + frames(1, 3)
    assert [c['count'] for c in whole] == [13, 13, runner.MAX_PARTS + 1]
    for noise in (0, 0.1):
        for k, column in enumerate(frames(0, 3, noise=noise, readout=0.1)):
            result = _circuit(2, [op for op, c in zip(ops, cols) if c <= k], noise=noise)
            assert np.allclose(column['probability'][-4:], [r['probability'] for r in result['rows']], atol=1e-4)
            assert np.allclose(column['bloch'][-6:], np.ravel(result['bloch']), atol=1e-4)
    assert column['amplitude'] is None and column['count'] == 2
    large = json.loads(runner.frames(json.dumps({'n': 10, 'ops': [['H', [q], None] for q in range(10)], 'cols': [0]*10, 'first': 0, 'last': 1})))[0]
    assert len(large['states']) == runner.MAX_ROWS and len(large['probability']) == 13*runner.MAX_ROWS

def test_sweep():
    """RY(x)|0>: <Z> = cos x, and the probabilities cos^2(x/2), sin^2(x/2); depolarizing noise shrinks <Z>"""
    request = {'n': 1, 'ops': [['RY', [0], 0.3]], 'index': 0, 'observable': 'Z', 'quantity': 'observable'}
    out = json.loads(runner.sweep(json.dumps(request)))
    x = np.array(out['angles'])
    assert np.allclose(out['series'][0]['values'], np.cos(x))
    out = json.loads(runner.sweep(json.dumps({**request, 'quantity': 'states'})))
    assert [s['name'] for s in out['series']] == ['0', '1']
    assert np.allclose(out['series'][1]['values'], np.sin(x/2)**2)
    from Qsun.Qnoise import NoiseModel, density_matrix, depolarizing
    out = json.loads(runner.sweep(json.dumps({**request, 'noise': 0.1})))
    model = NoiseModel().add_all_qubit_error(depolarizing(0.1), ['all'])
    exact = [density_matrix(runner._build(1, [['RY', [0], a]]), model).expectation('Z') for a in out['angles']]
    assert np.allclose(out['series'][0]['values'], exact)
    with pytest.raises(ValueError):
        runner.sweep(json.dumps({'n': 1, 'ops': [['H', [0], None]], 'index': 0}))

def test_table():
    lines = json.loads(runner.table(json.dumps({'n': 3, 'ops': [['H', [0], None], ['S', [0], None]]}))).split()
    assert lines[0] == 'state,probability,amplitude_real,amplitude_imag' and len(lines) == 9
    state, p, a, b = lines[5].split(',')
    assert state == '100' and np.allclose([float(p), float(a), float(b)], [0.5, 0, 0.5**0.5])
    assert len(json.loads(runner.table(json.dumps({'n': 2, 'ops': [], 'noise': 0.1}))).split()) == 5

def _overlap(a, b):
    return abs(np.vdot(a.amplitude, b.amplitude))

def test_import_qasm():
    """the imported circuit gives the state of the program, also for gates that the composer does not have"""
    from Qsun.Qqasm import from_qasm
    start = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; creg c[3]; ry(0.7) q[0]; ry(1.1) q[1]; ry(0.4) q[2];'
    for body, rewritten in [('h q[0]; cx q[0],q[1]; ccx q[0],q[1],q[2]; cswap q[2],q[0],q[1]; sx q[1]; tdg q[2]; crz(pi/3) q[2],q[0];', 0),
                            ('u3(0.1,0.2,0.3) q[0]; cy q[0],q[1]; ch q[1],q[2]; rxx(0.3) q[0],q[2]; sxdg q[1];', 5)]:
        for end in ('', 'measure q -> c;'):
            out = json.loads(runner.import_qasm(start + body + end))
            assert out['rewritten'] == rewritten
            assert _overlap(runner._build(3, runner._numbers(out['ops'])), from_qasm(start + body)) == pytest.approx(1)
    assert json.loads(runner.import_qasm('qreg q[1]; rx(-3*pi/4) q[0];'))['ops'] == [['RX', [0], '-3*pi/4']]
    for bad in ('qreg q[11];', 'qreg q[1]; reset q[0];', 'qreg q[1]; nogate q[0];', 'hello'):
        with pytest.raises(ValueError):
            runner.import_qasm(bad)

def test_optimize():
    """equivalent circuit, never a higher cost for the chosen objective"""
    rng = np.random.default_rng(0)
    key = {'two_qubit': 'cx', 't_count': 't', 'depth': 'two_qubit_depth', 'gates': 'gates'}
    toffolis = [['CCNOT', [0, 1, 2], None], ['CCNOT', [0, 1, 3], None]]
    circuits = [toffolis, [['H', [0], None], ['H', [0], None]], []]
    for _ in range(4):
        circuits.append([[['CNOT', rng.permutation(4)[:2].tolist(), None], ['RZ', [int(rng.integers(4))], 0.3], ['CSWAP', rng.permutation(4)[:3].tolist(), None],
                          ['T', [int(rng.integers(4))], None]][rng.integers(4)] for _ in range(10)])
    probe = [['RY', [q], 0.5 + 0.3*q] for q in range(4)]
    for ops in circuits:
        for objective in key:
            out = json.loads(runner.optimize(json.dumps({'n': 4, 'ops': ops, 'objective': objective})))
            assert _overlap(runner._build(4, probe + ops), runner._build(4, probe + runner._numbers(out['ops']))) == pytest.approx(1)
            assert out['after'][key[objective]] <= out['before'][key[objective]]
    assert (out['before']['cx'] >= 0) and json.loads(runner.optimize(json.dumps({'n': 4, 'ops': toffolis, 'objective': 't_count'})))['after']['t'] == 8

def test_notebook_cells(capsys):
    """the cells share their variables, and the last value is printed"""
    runner.reset_notebook()
    assert runner.run_cell('x = 2', None) == 'ok'
    assert runner.run_cell('x += 1\nx', None) == 'ok' and capsys.readouterr().out == '3\n'
    assert runner.run_cell('x;', None) == 'ok' and capsys.readouterr().out == ''
    assert runner.run_cell('y = 1\nx/0', None, 7) == 'error'
    err = capsys.readouterr().err
    assert '"cell 7", line 2' in err and 'runner.py' not in err
    assert runner.run_cell('def f(:', None) == 'error' and 'runner.py' not in capsys.readouterr().err
    runner.reset_notebook()
    assert runner.run_cell('x', None) == 'error' and 'NameError' in capsys.readouterr().err

def test_errors(capsys):
    assert runner.run_code('x = 1\nprint(x)\nx/0', None) == 'error'
    out, err = capsys.readouterr()
    assert out == '1\n' and 'line 3' in err and 'ZeroDivisionError' in err and 'runner.py' not in err
    assert runner.run_code('def f(:', None) == 'error'
    assert 'SyntaxError' in capsys.readouterr().err
    assert runner.run_code('raise ModuleNotFoundError(name="numpy_xyz")', None) == 'error'

def test_build(tmp_path):
    out = build.build_online(str(tmp_path))
    with open(os.path.join(out, 'manifest.json'), encoding='utf-8') as f:
        manifest = json.load(f)
    names = zipfile.ZipFile(os.path.join(out, manifest['package'])).namelist()
    assert 'Qsun/__init__.py' in names and 'Qsun/Qapplication/Qalgorithm/__init__.py' in names
    assert not any('checkpoint' in n or '__pycache__' in n for n in names)
    assert build.package_zip() == build.package_zip()
    assert len(manifest['notebooks']) == 15
    for notebook in manifest['notebooks']:
        with open(os.path.join(out, 'notebooks', notebook['id'] + '.ipynb'), encoding='utf-8') as f:
            assert all(set(c) == {'cell_type', 'source'} for c in json.load(f)['cells'])
        for name in notebook['files']:
            assert os.path.exists(os.path.join(out, 'notebooks', name))
    for name in ('index.html', 'style.css', 'app.js', 'composer.js', 'notebook.js', 'chart.js', 'motion.js', 'bloch.js', 'states.js', 'player.js', 'worker.js', 'runner.py', 'logo.svg'):
        assert os.path.exists(os.path.join(out, name))
