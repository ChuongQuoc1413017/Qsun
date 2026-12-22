# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Local rewriting passes (exact, up to a global phase)
    cancel_gates     : every gate is moved to the left through the gates it commutes with; when it meets a gate on the
                       same qubits it is merged (rotations about the same axis) or cancelled (inverse gates)
    fuse_one_qubit   : a run of one-qubit gates on a qubit becomes a named gate, a rotation, or RZ RY RZ when it is shorter
                       (runs of Clifford+T gates are never replaced by arbitrary rotations)
    simplify_zero_input : uses the input |0...0>: phases on qubits still in a basis state disappear, CNOTs with a constant
                       control become X or nothing (the result is equivalent on the input |0...0> only)

References: Y. Nam et al., npj Quantum Inf. 4, 23 (2018) (commutation and cancellation rules);
            D. Maslov, G. W. Dueck, D. M. Miller, C. Negrevergne, IEEE TCAD 27, 436 (2008) (templates)
"""
import numpy as np
from Qsun.Qcompiler.Qgate_tools import Gate, axis_angle, axis_gate, commute, one_qubit_gates, rotation_cost, wrap
from Qsun.Qsimulator.Qbase import apply_dense

_PERIOD = {'CP': 2*np.pi, 'CRX': 4*np.pi, 'CRY': 4*np.pi, 'CRZ': 4*np.pi}

def _combine(g, h):
    """gates equal to g followed by h (same set of qubits): a list of 0 or 1 entries, or None"""
    if len(g.qubits) == 1:
        a, b = axis_angle(g.name, g.extras), axis_angle(h.name, h.extras)
        if a and b and a[0] == b[0]:
            name = 'RZ' if a[0] == 'Z' and g.name == h.name == 'RZ' else None
            return axis_gate(a[0], a[1] + b[1], g.qubits[0], name)
        return [] if g.name == h.name == 'H' else None
    if g.name == h.name and g.name in _PERIOD:
        if g.qubits == h.qubits or g.name == 'CP':
            angle = wrap(float(np.real(g.extras[0])) + float(np.real(h.extras[0])), _PERIOD[g.name])
            return [] if abs(angle) < 1e-12 else [g.qubits + [g.name, angle]]
        return None
    if g.matrix is None or h.matrix is None:
        return [] if g.name == h.name and g.qubits == h.qubits else None
    if isinstance(g.matrix, tuple) and isinstance(h.matrix, tuple) and g.qubits == h.qubits:
        d = np.asarray(g.matrix[1])*np.asarray(h.matrix[1])
        return [] if np.allclose(d, d[0], atol=1e-10) else [g.qubits + ['Diag', {'diagonal': d}]]
    k = len(g.qubits)
    if k > 6 or isinstance(g.matrix, tuple) or isinstance(h.matrix, tuple):
        return None
    if g.name != h.name and 'U' not in (g.name, h.name):
        return None
    product = apply_dense(g.matrix, k, [g.qubits.index(q) for q in h.qubits], h.matrix)
    if abs(abs(np.trace(product)) - 2**k) < 1e-10:
        return []
    return None

def cancel_gates(log, window=60):
    """commutation-aware cancellation and merging; window: how many overlapping gates are searched to the left"""
    out = []
    on_qubit = {}                                  # positions (in `out`) of the gates on every qubit
    for entry in log:
        g = entry if isinstance(entry, Gate) else Gate(entry)
        if len(g.qubits) == 1 and axis_angle(g.name, g.extras) and not axis_gate(*axis_angle(g.name, g.extras), 0):
            continue                               # rotation by a multiple of 2 pi
        candidates = sorted({i for q in g.qubits for i in on_qubit.get(q, ())[-window:]}, reverse=True)[:window]
        for i in candidates:
            h = out[i]
            if h is None:
                continue
            if len(h.qubits) == len(g.qubits) and set(h.qubits) == set(g.qubits):
                new = _combine(h, g)
                if new is not None:
                    out[i] = Gate(new[0]) if new else None
                    if not new:
                        for q in h.qubits:
                            on_qubit[q].remove(i)
                    g = None
                    break
            if not commute(g, h):
                break
        if g is not None:
            for q in g.qubits:
                on_qubit.setdefault(q, []).append(len(out))
            out.append(g)
    return [g.entry for g in out if g is not None]

def fuse_one_qubit(log, style='zyz'):
    """resynthesis of the runs of one-qubit gates"""
    out, runs = [], {}
    def flush(q):
        run = runs.pop(q, [])
        if len(run) > 1 or style == 'u' and run:
            U = np.eye(2, dtype=complex)
            for g in run:
                U = g.matrix @ U
            new = one_qubit_gates(U, q, style)
            old_cost = np.sum([rotation_cost(g) for g in run], axis=0)
            new_cost = np.sum([rotation_cost(Gate(e)) for e in new], axis=0) if new else np.zeros(2, int)
            cheaper = (new_cost[1], new_cost[0], len(new)) <= (old_cost[1], old_cost[0], len(run))
            if cheaper or old_cost[1] > 0 and len(new) < len(run):
                out.extend(new)
                return
        out.extend(g.entry for g in run)
    for entry in log:
        g = Gate(entry)
        if len(g.qubits) == 1:
            runs.setdefault(g.qubits[0], []).append(g if not isinstance(g.matrix, tuple) else Gate(
                [g.qubits[0], 'U', {'controls': 0, 'matrix': np.diag(g.matrix[1])}]))
            continue
        for q in g.qubits:
            flush(q)
        out.append(entry)
    for q in list(runs):
        flush(q)
    return out

def simplify_zero_input(log, n):
    """simplifications that are valid when the circuit starts in |0...0>"""
    value = {q: 0 for q in range(n)}               # qubits known to be in a basis state
    out = []
    for entry in log:
        g = Gate(entry)
        known = [q for q in g.qubits if q in value]
        if known and len(known) == len(g.qubits) and all(g.types[q] in ('Z', 'I') for q in g.qubits):
            continue                               # a phase on a basis state is a global phase
        if g.name in ('CX', 'CCX') and any(q in value for q in g.qubits[:-1]):
            controls = [q for q in g.qubits[:-1] if q not in value]
            if any(value.get(q) == 0 for q in g.qubits[:-1]):
                continue
            entry = controls + [g.qubits[-1], {0: 'X', 1: 'CX'}[len(controls)]]
            g = Gate(entry)
        out.append(entry)
        if g.name == 'X' and g.qubits[0] in value:
            value[g.qubits[0]] ^= 1
        elif g.name == 'SWAP':
            a, b = g.qubits
            va, vb = value.pop(a, None), value.pop(b, None)
            value.update({q: v for q, v in ((a, vb), (b, va)) if v is not None})
        else:
            for q in g.qubits:
                if g.types[q] not in ('Z', 'I'):
                    value.pop(q, None)
    return out
