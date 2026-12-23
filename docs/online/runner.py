# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 24, 2026

Python side of Qsun Online (docs/online): loaded by worker.js into the Python interpreter of the browser (Pyodide)
    - run_circuit                 : simulate a circuit of the composer (all these functions: JSON in and JSON out)
    - sweep, table                : results as a function of one angle; all the probabilities as a CSV table
    - import_qasm, optimize       : circuits from an OpenQASM program or from Qsun.Qcompiler, written with the gates of the composer
    - run_code                    : run a program of the editor, with its figures and a short traceback
    - run_cell, reset_notebook    : run the cells of a notebook, which share their variables
It is plain Python without anything from the browser, so tests/test_online.py runs it as well
"""
import ast
import base64
import io
import json
import linecache
import sys
import traceback
import warnings
import numpy as np

GATES = ('H', 'X', 'Y', 'Z', 'S', 'T', 'Xsquare', 'RX', 'RY', 'RZ', 'Phase', 'CNOT', 'CPhase', 'CRX', 'CRY', 'CRZ',
         'SWAP', 'ISWAP', 'CCNOT', 'CSWAP')
MAX_QUBITS = 10
MAX_NOISY_QUBITS = 6                     # the density matrix has 4^n entries
MAX_ROWS = 32                            # basis states sent to the page
SWEEP_POINTS, NOISY_SWEEP_POINTS, SWEEP_STATES = 73, 37, 4      # fewer points for 5 or 6 noisy qubits
CHANNELS = ('depolarizing', 'bit_flip', 'phase_flip', 'amplitude_damping', 'phase_damping')
OPTIONAL = ('matplotlib', 'networkx', 'scipy')      # downloaded only when a program needs them
FILENAME = 'program.py'

def _build(n, ops):
    from Qsun import Qgates
    from Qsun.Qcircuit import Qubit
    circuit = Qubit(n)
    for name, qubits, angle in ops:
        if name not in GATES:
            raise ValueError(f"unknown gate '{name}'")
        getattr(Qgates, name)(circuit, *qubits, *([] if angle is None else [angle]))
    return circuit

def _simulate(request, ops=None):
    """(circuit, density matrix or None, noise model or None, expectation value of a Pauli string) of a request"""
    from Qsun.Qmeas import pauli_string_expectation
    n, noise, readout = int(request['n']), float(request.get('noise', 0)), float(request.get('readout', 0))
    if not 1 <= n <= MAX_QUBITS:
        raise ValueError(f'the composer has 1 to {MAX_QUBITS} qubits')
    circuit = _build(n, request['ops'] if ops is None else ops)
    if noise <= 0 and readout <= 0:
        return circuit, None, None, lambda p: float(pauli_string_expectation(circuit, p))
    if n > MAX_NOISY_QUBITS:
        raise ValueError(f'noise is limited to {MAX_NOISY_QUBITS} qubits here')
    from Qsun import Qnoise
    channel = request.get('channel', 'depolarizing')
    if channel not in CHANNELS:
        raise ValueError(f"unknown noise '{channel}'")
    model = Qnoise.NoiseModel()
    if noise > 0:
        model.add_all_qubit_error(getattr(Qnoise, channel)(noise), ['all'])
    if readout > 0:
        model.add_readout_error(readout)
    rho = Qnoise.density_matrix(circuit, model)
    return circuit, rho, model, lambda p: float(rho.expectation(p))

def _observable(request):
    """(Pauli string or None, message when it is not valid)"""
    n, observable = int(request['n']), str(request.get('observable', '')).strip().upper()
    if not observable:
        return None, None
    if len(observable) != n or set(observable) - set('IXYZ'):
        return None, f'Write {n} letters among I, X, Y, Z: one per qubit, qubit 0 first.'
    return observable, None

def run_circuit(request):
    """request: JSON of {'n': qubits, 'ops': [[gate, qubits, angle or None], ...], 'shots': int, 'observable': Pauli string
    or '', 'noise': p, 'channel': name in CHANNELS, 'readout': error probability}; returns the results shown under the circuit"""
    from Qsun.Qmeas import measure_all
    from Qsun.Qvisual import layers
    request = json.loads(request)
    circuit, rho, model, expectation = _simulate(request)
    n, shots = int(request['n']), int(request.get('shots', 0))
    probabilities = np.asarray(circuit.probabilities() if rho is None else rho.probabilities(), dtype=float)

    counts = {}
    if shots:
        bits, numbers = measure_all(circuit, shots) if rho is None else rho.sample(shots, model)
        counts = {str(b): int(k) for b, k in zip(bits, numbers)}

    # small registers: every basis state in order; larger ones: the most likely states
    index = np.arange(2**n) if 2**n <= 16 else np.sort(np.argsort(-probabilities, kind='stable')[:MAX_ROWS])
    if 2**n > 16:
        index = index[probabilities[index] > 1e-12]
    rows = []
    for i in index:
        a, label = complex(circuit.amplitude[i]), format(int(i), f'0{n}b')
        rows.append({'state': label, 'probability': float(probabilities[i]), 'count': counts.get(label, 0),
                     'amplitude': None if rho is not None else [a.real, a.imag]})
    result = {'rows': rows, 'n_states': 2**n, 'n_nonzero': int(np.sum(probabilities > 1e-12)), 'shots': shots,
              'bloch': [[expectation('I'*q + p + 'I'*(n - 1 - q)) for p in 'XYZ'] for q in range(n)],
              'gates': len(circuit.visual), 'depth': len(layers(circuit.visual, span=False)),
              'qasm': circuit.to_qasm(), 'text': circuit.circuit_text(max_width=None)}
    if rho is not None:
        result['fidelity'], result['purity'] = float(rho.fidelity(circuit)), float(rho.purity())
    observable, message = _observable(request)
    if message:
        result['observable_error'] = message
    elif observable:
        result['observable'] = expectation(observable)
    return json.dumps(result)

def sweep(request):
    """results for the angles -2 pi ... 2 pi of the gate number request['index']: the expectation value of the observable, or
    the probabilities of the basis states that change the most (request['quantity']: 'observable' or 'states')"""
    request = json.loads(request)
    index, observable = int(request['index']), _observable(request)[0]
    name, qubits, angle = request['ops'][index]
    if angle is None:
        raise ValueError(f'{name} has no angle')
    slow = float(request.get('noise', 0)) > 0 and int(request['n']) > 4
    angles = np.linspace(-2*np.pi, 2*np.pi, NOISY_SWEEP_POINTS if slow else SWEEP_POINTS)
    use_observable = request.get('quantity') == 'observable' and observable is not None
    values = []
    for x in angles:
        ops = [[name, qubits, float(x)] if k == index else op for k, op in enumerate(request['ops'])]
        circuit, rho, _, expectation = _simulate({**request, 'readout': 0}, ops)
        values.append([expectation(observable)] if use_observable else (circuit if rho is None else rho).probabilities())
    values = np.asarray(values, dtype=float)
    if use_observable:
        series = [(f'<{observable}>', values[:, 0])]
    else:
        change = np.ptp(values, axis=0)
        best = np.sort(np.argsort(-change, kind='stable')[:SWEEP_STATES])
        series = [(format(int(k), f"0{int(request['n'])}b"), values[:, k]) for k in best if change[k] > 1e-9 or len(best) <= 2]
        if not series:                                  # nothing changes: the most likely state
            k = int(values[0].argmax())
            series = [(format(k, f"0{int(request['n'])}b"), values[:, k])]
    return json.dumps({'angles': angles.tolist(), 'quantity': 'observable' if use_observable else 'states',
                       'series': [{'name': k, 'values': v.tolist()} for k, v in series]})

def table(request):
    """CSV table of all the basis states: exact probabilities, and amplitudes when there is no noise"""
    request = json.loads(request)
    circuit, rho, _, _ = _simulate(request)
    n = int(request['n'])
    if rho is not None:
        rows = [f'{x:0{n}b},{p:.12g}' for x, p in enumerate(rho.probabilities())]
        return json.dumps('\n'.join(['state,probability'] + rows) + '\n')
    rows = [f'{x:0{n}b},{abs(a)**2:.12g},{a.real:.12g},{a.imag:.12g}' for x, a in enumerate(circuit.amplitude)]
    return json.dumps('\n'.join(['state,probability,amplitude_real,amplitude_imag'] + rows) + '\n')

_LOG_NAMES = {'XS': 'Xsquare', 'P': 'Phase', 'CP': 'CPhase', 'CX': 'CNOT', 'CCX': 'CCNOT'}

def _angle_text(phi):
    """multiple of pi when it is exact (pi/2, -3*pi/4), otherwise the number"""
    for d in (1, 2, 3, 4, 6, 8, 16):
        k = round(phi*d/np.pi)
        if k and abs(phi*d/np.pi - k) < 1e-12:
            return ('-' if k < 0 else '') + ('' if abs(k) == 1 else f'{abs(k)}*') + 'pi' + ('' if d == 1 else f'/{d}')
    return repr(float(phi))

def _composer_ops(log, n):
    """a gate log with the gates of the composer: [[gate, qubits, angle text or None], ...], and the number of gates that had to
    be written as RZ, RY and CNOT (equal up to a global phase)"""
    from Qsun.Qcompiler import compile_circuit
    from Qsun.Qsimulator import Circuit
    ops, rewritten = [], 0
    for entry in log:
        k = next(i for i, x in enumerate(entry) if isinstance(x, str))
        qubits, name, extras = [int(q) for q in entry[:k]], _LOG_NAMES.get(entry[k], entry[k]), entry[k+1:]
        if name == 'CSWAP':
            qubits = qubits[2:] + qubits[:2]              # the log has the control at the end
        if name in GATES and not any(isinstance(x, dict) for x in extras):
            ops.append([name, qubits, _angle_text(float(extras[0])) if extras else None])
        else:
            rewritten += 1
            compiled = compile_circuit(Circuit.from_log(n, [entry]), level=1, basis='zyz').circuit.visual
            ops += _composer_ops(compiled, n)[0]
    return ops, rewritten

def _numbers(ops):
    from Qsun.Qqasm import evaluate
    return [[name, qubits, None if angle is None else evaluate(angle)] for name, qubits, angle in ops]

def _check_same(circuit, n, ops):
    from Qsun.Qperformance.Qverify import circuit_equivalence
    if not circuit_equivalence(circuit, _build(n, _numbers(ops)), method='auto').accepted:
        raise ArithmeticError('the new circuit is not equivalent to the original one: please report this program')

def import_qasm(source):
    """the circuit of an OpenQASM 2 or 3 program; final measurements are left out"""
    from Qsun.Qqasm import from_qasm, qasm_operations
    n, operations, _ = qasm_operations(source)
    if not 1 <= n <= MAX_QUBITS:
        raise ValueError(f'this program has {n} qubits, the composer has 1 to {MAX_QUBITS}: use from_qasm in the Python editor')
    if any(op[0] == 'reset' for op in operations):
        raise ValueError('the composer has no reset: use from_qasm in the Python editor')
    circuit = from_qasm(source, lazy=True)
    ops, rewritten = _composer_ops(circuit.visual, n)
    if rewritten:
        _check_same(_from_log(n, circuit.visual), n, ops)
    return json.dumps({'n': n, 'ops': ops, 'rewritten': rewritten})

def _from_log(n, log):
    from Qsun.Qsimulator import Circuit
    return Circuit.from_log(n, log)

def optimize(request):
    """an equivalent circuit with a lower cost, request['objective']: 'two_qubit', 't_count', 'depth' or 'gates'"""
    from Qsun.Qcompiler import circuit_metrics, compile_circuit
    request = json.loads(request)
    n = int(request['n'])
    circuit = _build(n, request['ops'])
    result = compile_circuit(circuit, objective=request['objective'])
    ops, _ = _composer_ops(result.circuit.visual, n)
    _check_same(circuit, n, ops)
    before, after = circuit_metrics(circuit.visual), circuit_metrics(_build(n, _numbers(ops)).visual)
    return json.dumps({'n': n, 'ops': ops, 'before': {k: int(v) for k, v in before.items()},
                       'after': {k: int(v) for k, v in after.items()}})

def _figures(send_figure):
    """send the open matplotlib figures as PNG images (base64) and close them"""
    plt = sys.modules.get('matplotlib.pyplot')
    if plt is None:
        return
    for number in plt.get_fignums():
        buffer = io.BytesIO()
        plt.figure(number).savefig(buffer, format='png', dpi=130, bbox_inches='tight')
        send_figure(base64.b64encode(buffer.getvalue()).decode())
    plt.close('all')

def _run(source, filename, namespace, send_figure, last_value=False):
    """run source in namespace; the output goes to sys.stdout and the errors to sys.stderr
    returns 'ok', 'error', or the name of an optional package to download before the program is run again"""
    if 'matplotlib' in sys.modules:
        import matplotlib.pyplot as plt
        plt.close('all')
    if _available('matplotlib'):
        import matplotlib
        matplotlib.use('Agg')
        warnings.filterwarnings('ignore', category=matplotlib.MatplotlibDeprecationWarning)      # about matplotlib itself, not the program
        import matplotlib.pyplot as plt
        plt.show = lambda *args, **kwargs: _figures(send_figure)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)      # source lines in the traceback
    status = 'ok'
    try:
        tree = ast.parse(source, filename)
        last = tree.body.pop() if last_value and tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, filename, 'exec'), namespace)
        if last is not None:
            value = eval(compile(ast.Expression(last.value), filename, 'eval'), namespace)
            if value is not None and not source.rstrip().endswith(';') and type(value).__name__ != 'Figure':
                print(repr(value))
    except SystemExit:
        pass
    except BaseException as error:
        missing = (getattr(error, 'name', None) or '').split('.')[0]
        if isinstance(error, ModuleNotFoundError) and missing in OPTIONAL and not _available(missing):
            return missing
        trace = error.__traceback__.tb_next                                # without the frame of this function
        sys.stdout.flush()
        sys.stderr.write(''.join(traceback.format_exception(type(error), error, None if isinstance(error, SyntaxError) else trace)))
        status = 'error'
    _figures(send_figure)
    sys.stdout.flush()
    sys.stderr.flush()
    return status

def run_code(source, send_figure):
    """run a program in a new namespace"""
    return _run(source, FILENAME, {'__name__': '__main__', 'input': _input}, send_figure)

_NOTEBOOK = {}

def reset_notebook():
    """forget the variables of the notebook"""
    _NOTEBOOK.clear()
    _NOTEBOOK.update({'__name__': '__main__', 'input': _input, 'display': lambda *values: print(*map(repr, values), sep='\n')})

def run_cell(source, send_figure, number=1):
    """run a cell with the variables of the cells before it, and print the value of its last line"""
    if not _NOTEBOOK:
        reset_notebook()
    return _run(source, f'cell {number}', _NOTEBOOK, send_figure, last_value=True)

def _input(prompt=''):
    raise RuntimeError('input() does not work in the browser: write the value in the program')

def _available(name):
    from importlib.util import find_spec
    return name in sys.modules or find_spec(name) is not None
