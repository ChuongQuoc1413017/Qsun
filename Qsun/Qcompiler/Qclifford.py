# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Clifford circuits: tableau and resynthesis
    a Clifford unitary U is fixed (up to a global phase) by the images U X_j U^dagger and U Z_j U^dagger, a 2n x 2n binary
    matrix with signs (clifford_tableau): O(n) per gate, any number of qubits; two Clifford circuits are equivalent exactly
    when their tableaux are equal
    clifford_circuit    : a circuit for a tableau, greedy choice of the cheapest qubit to disentangle (O(n^2) CNOTs)
    resynthesize_clifford : the maximal Clifford parts of a circuit are replaced when the new circuit is cheaper

References: S. Aaronson and D. Gottesman, Phys. Rev. A 70, 052328 (2004);
            S. Bravyi, R. Shaydulin, S. Hu, D. Maslov, Quantum 5, 580 (2021) (greedy Clifford compiler)
"""
import numpy as np
from Qsun.Qcompiler.Qgate_tools import Gate, circuit_metrics, clifford_words, entry_info, inverse_entry
from Qsun.Qsimulator.Qpauli import clifford_table, conjugate
from Qsun.Qsimulator.Qstabilizer import _gate_table, is_clifford_entry

def clifford_tableau(log, n):
    """(x, z, k): rows 0..n-1 are U X_j U^dagger, rows n..2n-1 are U Z_j U^dagger, as i^k prod X^x Z^z"""
    x = np.concatenate([np.eye(n, dtype=bool), np.zeros((n, n), bool)])
    z = np.concatenate([np.zeros((n, n), bool), np.eye(n, dtype=bool)])
    k = np.zeros(2*n, np.int64)
    for entry in log:
        qubits, table, _ = _gate_table(entry)
        if table is None:
            raise ValueError(f"the gate {entry[len(qubits)]} is not a Clifford gate")
        k = conjugate(x, z, k, qubits, table)
    return x, z, k

_ONE_QUBIT = {}

def _one_qubit_choices():
    """(a, b) -> shortest Clifford word that maps the Pauli pair (a, b) on one qubit to its canonical form, where a, b are
    (x, z) bits: (X, Z) if they anticommute, (X, X) if equal, (X, I), (I, Z)"""
    if not _ONE_QUBIT:
        tables = [(w, clifford_table(_word_matrix(w))) for w in sorted(clifford_words().values(), key=len)]
        for a in range(4):
            for b in range(4):
                goal = (0, 0) if a == b == 0 else ((2, 0) if b == 0 else ((0, 1) if a == 0 else
                                                                         ((2, 2) if a == b else (2, 1))))
                for word, (tx, tz, _) in tables:
                    image = tuple(2*int(tx[i, 0]) + int(tz[i, 0]) for i in (a, b))
                    if image == goal:
                        _ONE_QUBIT[a, b] = (word, goal)
                        break
    return _ONE_QUBIT

def _word_matrix(word):
    U = np.eye(2, dtype=complex)
    for g in word:
        U = entry_info([0] + list(g))[2] @ U
    return U

def clifford_circuit(tableau, n):
    """gate log of a Clifford tableau"""
    x, z, k = (np.array(a) for a in tableau)
    done = []                                      # gates applied on the left of U until it becomes a permutation
    def do(entry):
        nonlocal k
        qubits, table, _ = _gate_table(entry)
        k = conjugate(x, z, k, qubits, table)
        done.append(entry)
    choices = _one_qubit_choices()
    left, free = list(range(n)), list(range(n))    # logical rows and physical qubits not yet fixed
    place = {}
    def kinds(i):
        a, b = 2*x[i, free] + z[i, free], 2*x[n + i, free] + z[n + i, free]
        return [choices[int(p), int(q)][1] for p, q in zip(a, b)]
    while left:
        best = None
        for i in left:                             # CNOTs needed to disentangle the pair of rows i
            kind = kinds(i)
            count = {g: kind.count(g) for g in ((2, 1), (2, 2), (2, 0), (0, 1))}
            cost = 3*(count[2, 1] - 1)//2 + 2*count[2, 2] + count[2, 0] + count[0, 1]
            home = i in free and kind[free.index(i)] == (2, 1)
            if best is None or (cost + 3*(not home), cost) < best[0]:
                best = ((cost + 3*(not home), cost), i, kind, home)
        _, i, kind, home = best
        for q in free:
            word, _ = choices[int(2*x[i, q] + z[i, q]), int(2*x[n + i, q] + z[n + i, q])]
            for g in word:
                do([q] + list(g))
        both = [q for q, g in zip(free, kind) if g == (2, 1)]
        target = i if home else both[0]
        both.remove(target)
        x_only = [q for q, g in zip(free, kind) if g == (2, 0)]
        z_only = [q for q, g in zip(free, kind) if g == (0, 1)]
        for a, b in zip(both[::2], both[1::2]):    # (X, Z)(X, Z) -> (X, I)(I, Z)
            do([a, b, 'CX'])
            x_only.append(a)
            z_only.append(b)
        for q in (q for q, g in zip(free, kind) if g == (2, 2)):           # (X, X) -> (I, X) -> (I, Z)
            do([target, q, 'CX'])
            do([q, 'H'])
            z_only.append(q)
        for q in x_only:
            do([target, q, 'CX'])
        for q in z_only:
            do([q, target, 'CX'])
        sx, sz = k[i] % 4 == 2, k[n + i] % 4 == 2                          # signs of X and Z
        if sx or sz:
            do([target, 'Y' if sx and sz else ('Z' if sx else 'X')])
        place[i] = target
        left.remove(i)
        free.remove(target)
    swaps, where = [], list(range(n))              # U_done U sends the logical qubit i to place[i]
    for i in range(n):
        a, b = where[i], place[i]
        if a != b:
            swaps.append([a, b, 'SWAP'])
            where[where.index(b)] = a
            where[i] = b
    return swaps + [inverse_entry(e) for e in reversed(done)]

def clifford_parts(log):
    """[(is_clifford, gates), ...]: gates on disjoint qubits are exchanged so that the Clifford parts are maximal"""
    rest = [(list(e), is_clifford_entry(e), Gate(e).qubits) for e in log]
    parts, kind = [], True
    while rest:
        block, later, blocked = [], [], set()
        for item in rest:
            if item[1] == kind and blocked.isdisjoint(item[2]):
                block.append(item[0])
            else:
                later.append(item)
                blocked.update(item[2])
        if block:
            parts.append((kind, block))
        rest, kind = later, not kind
    return parts

def resynthesize_clifford(log, n, key=None):
    """replace the Clifford parts by the circuit of their tableau when key(metrics) is lower, default (cx, gates)"""
    key = key or (lambda m: (m['cx'], m['gates']))
    out = []
    for is_clifford, gates in clifford_parts(log):
        if is_clifford and len(gates) > 2:
            support = sorted({q for e in gates for q in Gate(e).qubits})
            local = {q: i for i, q in enumerate(support)}
            small = [[local[q] for q in Gate(e).qubits] + e[len(Gate(e).qubits):] for e in gates]
            new = clifford_circuit(clifford_tableau(small, len(support)), len(support))
            if key(circuit_metrics(new)) < key(circuit_metrics(gates)):
                gates = [[support[q] for q in Gate(e).qubits] + e[len(Gate(e).qubits):] for e in new]
        out += gates
    return out
