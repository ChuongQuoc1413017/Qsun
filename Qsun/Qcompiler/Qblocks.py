# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Two-qubit block resynthesis
    consecutive gates that act only on the same pair of qubits form a block, i.e. one 4x4 unitary; it is replaced by the
    circuit with the minimal number of CNOTs (0 to 3, KAK decomposition) when this lowers the cost of the block

References: G. Vidal and C. M. Dawson, Phys. Rev. A 69, 010301 (2004);
            A. W. Cross et al., Phys. Rev. A 100, 032328 (2019) (approximate two-qubit synthesis)
"""
import numpy as np
from Qsun.Qcompiler.Qgate_tools import Gate, cx_cost, rotation_cost
from Qsun.Qcompiler.Qdecompose import _DIAGONALS, interaction, kak, two_qubit_circuit, two_qubit_cnots
from Qsun.Qsimulator.Qbase import apply_dense

def collect_blocks(log):
    """split a gate log into blocks: list of (pair or None, [gates]); None: a gate on three qubits or more, or one-qubit
    gates outside every block. The blocks in this order give the same circuit"""
    blocks, active = [], {}
    for entry in log:
        g = Gate(entry)
        qs = g.qubits
        if len(qs) == 1:
            q = qs[0]
            if q not in active:
                active[q] = [None, []]             # one-qubit gates waiting for a two-qubit gate
                blocks.append(active[q])
            active[q][1].append(g)
        elif len(qs) == 2 and g.matrix is not None:
            a, b = qs
            pair = tuple(sorted(qs))
            if a in active and active[a] is active.get(b) and active[a][0] == pair:
                active[a][1].append(g)
                continue
            block = [pair, []]
            for q in qs:                           # absorb the waiting one-qubit gates
                if q in active and active[q][0] is None:
                    block[1].extend(active[q][1])
                    active[q][1] = []
            block[1].append(g)
            blocks.append(block)
            active[a] = active[b] = block
        else:
            blocks.append([None, [g]])
            for q in qs:
                active.pop(q, None)
    return [(pair, gates) for pair, gates in blocks if gates]

def block_unitary(pair, gates):
    U = np.eye(4, dtype=complex)
    for g in gates:
        U = apply_dense(U, 2, [pair.index(q) for q in g.qubits], g.matrix)
    return U

def _cost(gates, objective):
    t = np.sum([rotation_cost(g) for g in gates], axis=0) if gates else (0, 0)
    cx = sum(cx_cost(g) for g in gates)
    if objective == 't_count':
        return (int(t[1]), int(t[0]), cx, len(gates))
    return (cx, len(gates))

def approximate_coordinates(U, budget):
    """(unitary, error): U with its Weyl coordinates moved to the class with the fewest CNOTs whose error is <= budget
    error = 2 sin(L/4), L = spread of the eigenphases of exp(i (da XX + db YY + dc ZZ))"""
    K1, x, K2 = kak(U)
    x = np.array(x)
    n_cx = two_qubit_cnots(U)
    for m, goal in enumerate((np.zeros(3), np.array([np.pi/4, 0, 0]), np.array([x[0], x[1], 0]))[:n_cx]):
        phases = (x - goal) @ _DIAGONALS
        error = float(2*np.sin((phases.max() - phases.min())/4))
        if error <= budget:
            return K1 @ interaction(*goal) @ K2, error
    return U, 0.0

def resynthesize_blocks(log, objective='two_qubit', style='zyz', epsilon=0.0):
    """replace every two-qubit block by its KAK circuit when the cost (objective) is lower
    epsilon > 0: the blocks may change by a total error <= epsilon, then (new log, error bound) is returned"""
    out, spent = [], 0.0
    for pair, gates in collect_blocks(log):
        if pair is not None and (len(gates) > 1 or epsilon > 0):
            old = _cost(gates, objective)
            U = block_unitary(pair, gates)
            choices = [(U, 0.0)]
            if epsilon > 0:
                near = approximate_coordinates(U, epsilon - spent)
                choices += [near] if near[1] > 0 else []
            best = None
            for V, error in choices:
                new = two_qubit_circuit(V, pair, style)
                cost = _cost([Gate(e) for e in new], objective)
                if cost < old:
                    best, old = (new, error), cost
            if best is not None:
                out += best[0]
                spent += best[1]
                continue
        out += [g.entry for g in gates]
    return (out, spent) if epsilon > 0 else out
