# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

More feature maps for quantum machine learning
    Basis_encode     : a bitstring as one basis state
    Pauli_encode     : general Pauli feature map: layers of H on every qubit, then exp(-i phi_S(x) P_S/2) for each word P
                       ('Z', 'ZZ', 'YY', ...) on neighbours, with phi_i = 2 x_i for one letter and
                       phi_S = 2 prod_{i in S} (pi - x_i) for several letters
    Heisenberg_encode: time evolution of a spin chain, n features on n + 1 qubits: random product state, then n_steps
                       Trotter steps of exp(-i (t/n_steps) x_j (X_j X_{j+1} + Y_j Y_{j+1} + Z_j Z_{j+1}))
    pauli_rotation   : exp(-i phi P/2) with CNOT and one RZ

References: V. Havlicek et al., Nature 567, 209 (2019) (Pauli feature maps); H.-Y. Huang et al., Nat. Commun. 12, 2631 (2021)
            (Hamiltonian evolution)
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, H, RX, RY, RZ, X
from Qsun.Qencodes.Qstandard import _array

def pauli_rotation(circuit, letters, qubits, phi):
    """exp(-i phi P/2), P = letters[k] on qubits[k]"""
    if len(letters) != len(qubits) or len(set(qubits)) != len(qubits) or set(letters) - set('XYZ') or not letters:
        raise ValueError("one letter X, Y or Z is needed for every (different) qubit")
    for c, q in zip(letters, qubits):
        if c == 'X':
            H(circuit, q)
        elif c == 'Y':
            RX(circuit, q, np.pi/2)
    for a, b in zip(qubits, qubits[1:]):
        CNOT(circuit, a, b)
    RZ(circuit, qubits[-1], phi)
    for a, b in reversed(list(zip(qubits, qubits[1:]))):
        CNOT(circuit, a, b)
    for c, q in zip(letters, qubits):
        if c == 'X':
            H(circuit, q)
        elif c == 'Y':
            RX(circuit, q, -np.pi/2)

def Basis_encode(bits):
    '''Encode a bitstring (string or list of 0/1) into one basis state'''
    bits = [int(b) for b in bits]
    if len(bits) == 0 or set(bits) - {0, 1}:
        raise ValueError("the sample must contain zeros and ones")
    circuit = Qubit(len(bits))
    for q, b in enumerate(bits):
        if b:
            X(circuit, q)
    return circuit

def Pauli_encode(sample, paulis=('Z', 'ZZ'), n_layers=2):
    '''Encode each feature into one qubit with a Pauli feature map; paulis: words applied on neighbouring qubits'''
    sample = _array(sample)
    n_qubit = len(sample)
    if any(len(p) == 0 or set(p) - set('XYZ') for p in paulis):
        raise ValueError("the words must contain the letters X, Y and Z")
    circuit_initial = Qubit(n_qubit)
    for layer in range(n_layers):
        for q in range(n_qubit):
            H(circuit_initial, q)
        for word in paulis:
            for start in range(n_qubit - len(word) + 1):
                qubits = list(range(start, start + len(word)))
                phi = 2.0*sample[start]
                if len(word) > 1:
                    phi = 2.0
                    for q in qubits:
                        phi = phi*(np.pi - sample[q])
                pauli_rotation(circuit_initial, word, qubits, phi)
    return circuit_initial

def Heisenberg_encode(sample, n_steps=None, time=None, seed=0):
    '''Encode n features into n + 1 qubits by the time evolution of a Heisenberg chain
    n_steps: Trotter steps (default 10); time: total time t (default n/3); seed: of the initial product state'''
    sample = _array(sample)
    n = len(sample)
    n_steps, time = 10 if n_steps is None else n_steps, n/3 if time is None else time
    circuit_initial, rng = Qubit(n + 1), np.random.default_rng(seed)
    for q in range(n + 1):                                   # Haar random one-qubit states
        RY(circuit_initial, q, float(np.arccos(rng.uniform(-1, 1))))
        RZ(circuit_initial, q, float(rng.uniform(0, 2*np.pi)))
    for step in range(n_steps):
        for j in range(n):
            for letters in ('XX', 'YY', 'ZZ'):
                pauli_rotation(circuit_initial, letters, [j, j + 1], 2.0*time/n_steps*sample[j])
    return circuit_initial
