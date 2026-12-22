# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Reading Qsun gate logs (circuit.visual) for the simulators: name, qubits and matrix of every entry
(the matrices come from Qsun.Qnoise.gate_matrix, which replays any logged gate)
"""
import numpy as np
from Qsun.Qnoise.Qnoise_model import entry_qubits
from Qsun.Qnoise.Qdensity import gate_matrix

def entry_name_qubits(entry):
    """(name, qubits) of a log entry"""
    return entry_qubits(entry)

def entry_matrix(entry):
    """(qubits, matrix) with the matrix acting on the qubits in the listed order (first = most significant),
    or (qubits, ('diagonal', d)) for diagonal black boxes"""
    qubits, M = gate_matrix(entry)
    if isinstance(M, tuple) and M[0] == 'diffusion':             # 2|s><s| - I. Updated on Tuesday Dec 22, 2026: as a matrix
        k = len(qubits)
        if k > 10:
            raise ValueError("this simulator supports the Grover diffusion on at most 10 qubits (see expand_diffusion)")
        M = np.full((2**k, 2**k), 2/2**k, dtype=complex) - np.eye(2**k)
    return list(qubits), M

def expand_diffusion(log):
    """the Grover diffusion written as H on every qubit, the diagonal 2|0><0| - I, and H on every qubit: cheap for every
    simulator (only for circuits without noise, where the number of gates does not matter)
    Created on Tuesday Dec 22, 2026"""
    out = []
    for entry in log:
        name, qubits = entry_qubits(entry)
        if name != 'Diffusion':
            out.append(entry)
            continue
        diagonal = -np.ones(2**len(qubits))
        diagonal[0] = 1
        walls = [[q, 'H'] for q in qubits]
        out += walls + [list(qubits) + ['Diag', {'diagonal': diagonal}]] + walls
    return out
