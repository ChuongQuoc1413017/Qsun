# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Cost estimates of every simulator in Qsun.Qsimulator, from the gate log alone (before simulating)
    state_vector : memory 16 * 2^n bytes, ~ 4 * 2^n operations per gate
    stabilizer   : Clifford circuits only; n generators updated by a table lookup: ~ n 2^k / 64 word operations per
                   gate, plus n^3 / 64 for the canonical form used by amplitudes and expectations
    clifford_t   : terms <= product over the non-Clifford gates of their number of Pauli terms (T, RZ: 2,
                   CRZ: 4, Toffoli: 8); ~ (n + terms) 2^k / 64 per Clifford gate, terms * (Pauli terms) * n / 64 per
                   other gate, plus terms * n^2 / 64 for the outputs
    mps          : bond dimension across cut c is at most prod (operator Schmidt rank across c of every gate that
                   spans c) and at most 2^min(c, n - c); ~ chi^3 * 2^k operations per gate (plus SWAPs for distant
                   qubits); capped by max_bond (above it the MPS is truncated, i.e. approximate)
    sparse       : non-zero amplitudes <= product over gates of the largest number of non-zero entries in a
                   column of the gate matrix (1 for permutations and diagonal gates), at most 2^n; ~ nnz * 2^k * (8 + log2 nnz) per gate
                   (indices are gathered, sorted and merged: slower per amplitude than the in-place state vector)
All of them are upper bounds: interference can make the real cost smaller (e.g. H H = I).

Updated on Tuesday Dec 22, 2026: the new simulators
    decision_diagram    : nodes <= sum over the levels of min(2^level, non-zero amplitudes): a pessimistic bound, the real
                          size depends on repeated sub-vectors and is only known by running it
    reversible          : one basis state, when no gate branches
    feynman             : paths = product of the column non-zeros (before pruning), time per amplitude ~ gates * paths
    schrodinger_feynman : best cut c, paths = product of the Schmidt ranks across c, ~ gates * paths * 2^max(c, n - c)
    matchgate           : nearest-neighbour matchgates only, ~ n per gate and n^3 per output
    pauli_propagation   : strings <= product of the row non-zeros of the Pauli transfer matrices, for an observable that
                          every gate touches (the light cone of a local observable is smaller)
    tensor_network      : the operations of an actual contraction plan (only computed when the task is 'amplitude',
                          'probability' or 'expectation'; expectation: the worst case, an observable on every qubit)
TASKS says which outputs a method computes without a 2^n state vector: a method is applicable to `task` only then
"""
import numpy as np
from Qsun.Qsimulator.Qgates_log import entry_matrix, expand_diffusion, entry_name_qubits
from Qsun.Qsimulator.Qpauli import clifford_table, pauli_decomposition, diagonal_decomposition

_CACHE = {}
_ALL = ('amplitude', 'probability', 'sample', 'expectation')
TASKS = {'state_vector': _ALL, 'stabilizer': _ALL, 'clifford_t': _ALL, 'mps': _ALL, 'sparse': _ALL,
         'decision_diagram': _ALL, 'reversible': _ALL, 'tensor_network': ('amplitude', 'probability', 'expectation'),
         'feynman': ('amplitude', 'probability'), 'schrodinger_feynman': _ALL,
         'matchgate': ('probability', 'sample', 'expectation'), 'pauli_propagation': ('expectation',)}
_ON_REQUEST = ('schrodinger_feynman',)           # every output is computed again from the circuit: only for a given task
_PYTHON = 100                                    # cost of one interpreted node operation in vectorized operations

def _pow2(x):
    return 2.0**x if x < 1000 else float('inf')

def _analyse(entry):
    """dict(qubits, clifford, pauli_terms, column_nonzeros, schmidt) of one gate (cached by matrix)"""
    qubits, M = entry_matrix(entry)
    if isinstance(M, tuple):
        d = np.asarray(M[1])
        key = ('diag', d.tobytes())
        if key not in _CACHE:
            terms = len(diagonal_decomposition(d)[2]) if len(qubits) <= 16 else 2**len(qubits)
            _CACHE[key] = {'clifford': terms == 1, 'pauli_terms': terms, 'column_nonzeros': 1,
                           'schmidt': None, 'k': len(qubits), 'diagonal': True}
        return qubits, _CACHE[key]
    key = (len(qubits), M.tobytes())
    if key not in _CACHE:
        k = len(qubits)
        table = clifford_table(M) if k <= 4 else None
        terms = 1 if table is not None else (len(pauli_decomposition(M)[2]) if k <= 4 else 4**k)
        nonzeros = int(np.max(np.sum(np.abs(M) > 1e-12, axis=0)))
        # Updated on Tuesday Dec 22, 2026: only for k <= 6, larger gates use the upper bound 4^min(split, k - split) (2^k
        # decompositions of 2^k x 2^k matrices took 10 s for 9 qubits and minutes for 10)
        schmidt = {}
        for split in range(1, k) if k <= 6 else ():      # operator Schmidt rank: first `split` qubits | the rest
            T = M.reshape([2]*(2*k))
            for left in _subsets(k, split):
                right = [i for i in range(k) if i not in left]
                perm = list(left) + [k + i for i in left] + right + [k + i for i in right]
                R = np.transpose(T, perm).reshape(4**len(left), -1)
                schmidt[tuple(left)] = int(np.sum(np.linalg.svd(R, compute_uv=False) > 1e-10))
        _CACHE[key] = {'clifford': table is not None, 'pauli_terms': terms, 'column_nonzeros': nonzeros,
                       'schmidt': schmidt, 'k': k, 'diagonal': False}
    return qubits, _CACHE[key]

def _subsets(k, size):
    from itertools import combinations
    return list(combinations(range(k), size))

def estimate_costs(log, n, max_bond=256, max_terms=2**20, task=None):
    """per-method estimates (dict) for a gate log on n qubits; a method that cannot run has applicable = False"""
    log = expand_diffusion(log)
    gates = len(log)
    try:
        info = [_analyse(e) for e in log]
    except ValueError as error:                     # an entry without matrix data (old logs)
        return {'state_vector': _sv(n, gates), 'error': str(error)}
    # stabilizer / Clifford+T
    terms, ct_ops, decomposable = 1.0, 0.0, True
    for qubits, g in info:
        if g['clifford']:
            ct_ops += (n + terms)/64*2**g['k']          # tableau rows + term rows, one table lookup each
        else:
            if g['k'] > 4 and not g['diagonal']:
                decomposable = False
            ct_ops += terms*g['pauli_terms']*max(n, 1)/64
            terms = min(terms*g['pauli_terms'], 4.0**n)
    non_clifford = sum(not g['clifford'] for _, g in info)
    # MPS bond bounds
    log_chi = np.zeros(max(n - 1, 0))
    cap = np.array([min(c, n - c) for c in range(1, n)], dtype=float)
    mps_ops, max_block = 0.0, 0
    for qubits, g in info:
        k = g['k']
        max_block = max(max_block, k)
        if k == 1:
            mps_ops += 4*np.exp2(2*min(log_chi.max(initial=0), np.log2(max_bond)))
            continue
        span = range(min(qubits), max(qubits))
        for c in span:                              # cut between qubit c and c+1
            left = tuple(i for i, q in enumerate(qubits) if q <= c)
            if g['diagonal'] or g['schmidt'] is None:
                rank = 2**(2*min(len(left), k - len(left)))
            else:
                rank = g['schmidt'].get(left, 2**(2*min(len(left), k - len(left))))
            log_chi[c] = min(log_chi[c] + np.log2(max(rank, 1)), cap[c])
        chi = 2**min(log_chi.max(initial=0), np.log2(max_bond))
        mps_ops += (chi**3)*(2**k)*(1 + max(qubits) - min(qubits) - (k - 1))
    chi_bound = [int(round(2**v)) for v in log_chi]
    # sparse
    log_nnz, sparse_ops = 0.0, 0.0
    for qubits, g in info:
        log_nnz = min(log_nnz + np.log2(g['column_nonzeros']), n)
        sparse_ops += _pow2(log_nnz)*2**g['k']*(8 + log_nnz)     # gather, sort and merge of the indices
    methods = {
        'state_vector': _sv(n, gates),
        'stabilizer': {'applicable': non_clifford == 0,
                       'operations': sum(n/64*2**g['k'] for _, g in info) + n**3/64,    # gate updates + canonical form
                       'memory': 2*n*n/8 + 8*n, 'reason': None if non_clifford == 0 else f'{non_clifford} non-Clifford gates'},
        'clifford_t': {'applicable': decomposable and terms <= max_terms, 'terms_bound': terms,
                       'non_clifford_gates': non_clifford, 'operations': ct_ops + n**3/64 + terms*n*n/64,
                       'memory': terms*(2*n/8 + 16) + 2*n*n/8,
                       'reason': None if decomposable and terms <= max_terms else
                                 ('non-Clifford gates on > 4 qubits' if not decomposable else f'more than {max_terms} terms')},
        'mps': {'applicable': max_block <= 6 and n >= 1, 'bond_dimension_bound': chi_bound,
                'max_bond_bound': max(chi_bound, default=1), 'exact': max(chi_bound, default=1) <= max_bond,
                'operations': mps_ops, 'memory': 16*n*2*min(max(chi_bound, default=1), max_bond)**2,
                'reason': None if max_block <= 6 else f'gates on {max_block} > 6 qubits'},
        'sparse': {'applicable': n <= 62 and _pow2(log_nnz) <= max_terms, 'nonzeros_bound': _pow2(log_nnz), 'operations': sparse_ops,
                   'memory': 24*_pow2(log_nnz), 'reason': 'more than 62 qubits' if n > 62 else
                                                         (None if _pow2(log_nnz) <= max_terms else f'more than {max_terms} terms')},
    }
    methods.update(_new_methods(log, n, info, _pow2(log_nnz), task))
    for name, m in methods.items():                 # a method must compute what is asked for
        if m['applicable'] and not (task in TASKS[name] if task else TASKS[name] == _ALL and name not in _ON_REQUEST):
            m['applicable'] = False
            m['reason'] = f"only for task = {' / '.join(TASKS[name])}"
    methods.update(_approximate_methods(log, n, info, task))
    return methods

def _approximate_methods(log, n, info, task):
    """Monte Carlo and approximate simulators: reported, but never applicable, so 'auto' does not choose them"""
    samples, gates = 100000, len(log)
    quasi = {'applicable': False, 'operations': float(samples)*gates, 'memory': 2.0*samples*n,
             'reason': 'statistical error: only on request'}
    if task == 'expectation' and all(g['k'] <= 4 for _, g in info):
        from Qsun.Qsimulator.Qbase import dense_matrix
        from Qsun.Qsimulator.Qpropagation import heisenberg_transfer
        logs = [np.log2(np.abs(heisenberg_transfer([dense_matrix(e)[1]])).sum(axis=1).max()) for e in log]
        quasi['negativity_bound'] = _pow2(float(sum(logs)))
    parameters = 3.0*n + 2.0*n*n                             # default number of hidden units
    return {'quasi_probability': quasi,
            'neural_network': {'applicable': False, 'operations': gates*2000*parameters**2, 'memory': 16*2000*parameters,
                               'parameters': parameters, 'reason': 'approximate: only on request'}}

def _new_methods(log, n, info, nnz, task):
    """estimates of the simulators added on Dec 22, 2026"""
    from Qsun.Qsimulator.Qmatchgate import matchgate_rotation
    gates = len(log)
    nodes = sum(min(_pow2(l), nnz) for l in range(n))
    branching = [g['column_nonzeros'] for _, g in info]
    log_paths = float(sum(np.log2(b) for b in branching))
    out = {
        'decision_diagram': {'applicable': True, 'nodes_bound': nodes, 'operations': _PYTHON*gates*nodes,
                             'memory': 200.0*nodes, 'reason': None},
        'reversible': {'applicable': all(b == 1 for b in branching), 'operations': float(sum(g['k'] for _, g in info)),
                       'memory': float(n), 'reason': None if all(b == 1 for b in branching) else
                       'some gates create superpositions'},
        'feynman': {'applicable': True, 'paths_bound': _pow2(log_paths), 'operations': _pow2(log_paths)*max(gates, 1),
                    'memory': 2.0**14*(n + 16) + 100.0*gates, 'reason': None}}
    # Schroedinger-Feynman: Schmidt ranks across every cut
    log_rank, crossing = np.zeros(max(n - 1, 0)), np.zeros(max(n - 1, 0))
    for qubits, g in info:
        for c in range(min(qubits), max(qubits)):
            left = tuple(i for i, q in enumerate(qubits) if q <= c)
            size = min(len(left), g['k'] - len(left))
            rank = 2**size if g['diagonal'] else (g['schmidt'] or {}).get(left, 4**size)
            log_rank[c] += np.log2(max(rank, 1))
            crossing[c] += rank > 1
    if n >= 2:
        sides = np.maximum(np.arange(1, n), n - np.arange(1, n)).astype(float)
        c = int(np.argmin(log_rank + sides))
        out['schrodinger_feynman'] = {'applicable': bool(sides[c] <= 30), 'cut': c + 1, 'paths': _pow2(log_rank[c]),
                                      'operations': 4*gates*_pow2(log_rank[c] + sides[c]),
                                      'memory': 32*_pow2(sides[c])*(crossing[c] + 1),
                                      'reason': None if sides[c] <= 30 else 'one side of the cut has more than 30 qubits'}
        if task in ('sample', 'expectation', 'probability'):       # the factors of all the paths are stored
            out['schrodinger_feynman']['memory'] += 32*_pow2(min(log_rank[c], n - sides[c]) + sides[c])
    else:
        out['schrodinger_feynman'] = {'applicable': False, 'operations': np.inf, 'memory': 0.0, 'reason': 'one qubit'}
    free = all(g['k'] <= 4 and matchgate_rotation(*entry_matrix(e)) is not None for e, (_, g) in zip(log, info))
    out['matchgate'] = {'applicable': free, 'operations': 8.0*n*gates + (2.0*n)**3, 'memory': 32.0*n*n,
                        'reason': None if free else 'some gates are not nearest-neighbour matchgates'}
    small = all(g['k'] <= 4 for _, g in info)
    pauli = {'applicable': small, 'operations': np.inf, 'memory': 0.0,
             'reason': None if small else 'gates on more than 4 qubits'}
    if small and task == 'expectation':
        from Qsun.Qsimulator.Qpropagation import heisenberg_transfer
        from Qsun.Qsimulator.Qbase import dense_matrix
        log_terms = np.array([0.0])
        total = 0.0
        for e, (_, g) in zip(log, info):
            if 'pauli_growth' not in g:
                g['pauli_growth'] = int(np.max(np.count_nonzero(heisenberg_transfer([dense_matrix(e)[1]]), axis=1)))
            log_terms += np.log2(g['pauli_growth'])
            total += _pow2(min(log_terms[0], 2.0*n))
        terms = _pow2(min(log_terms[0], 2.0*n))
        pauli.update({'terms_bound': terms, 'operations': total*max(n, 1)/4, 'memory': terms*(2*n + 8)})
    out['pauli_propagation'] = pauli
    network = {'applicable': all(g['k'] <= 6 for _, g in info), 'operations': np.inf, 'memory': 0.0, 'reason': None}
    if not network['applicable']:
        network['reason'] = 'gates on more than 6 qubits'
    elif task in ('amplitude', 'probability', 'expectation'):
        from Qsun.Qsimulator.Qtensor import TensorNetworkSimulator
        plan = TensorNetworkSimulator(n, trials=2).run(log).plan('Z'*n if task == 'expectation' else None)
        network.update({'width': plan['width'], 'slices': plan['slices'], 'operations': plan['operations'],
                        'memory': 32*_pow2(plan['width'])})
    out['tensor_network'] = network
    return out

def _sv(n, gates):
    return {'applicable': True, 'memory': 16.0*_pow2(n), 'operations': 4.0*gates*_pow2(n)}

def choose(methods, max_memory=8*2**30, exact=True):
    """cheapest applicable method (exact ones only when exact=True) with memory <= max_memory
    when nothing fits: 'mps' (truncated: simulate checks its error) or 'state_vector'"""
    best, best_cost = None, np.inf
    for name, m in methods.items():
        if not isinstance(m, dict) or not m.get('applicable', False):
            continue
        if exact and name == 'mps' and not m.get('exact', True):
            continue
        if m['memory'] > max_memory:
            continue
        if m['operations'] < best_cost:
            best, best_cost = name, m['operations']
    if best is None:                                # nothing fits: the truncated MPS if possible
        best = 'mps' if methods.get('mps', {}).get('applicable') else 'state_vector'
    return best
