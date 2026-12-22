# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

How good is an encoding?
    encoding_cost         : qubits, gates, CNOT and depth of an encoding circuit
    encoding_concentration: does the average state of a data set approach the maximally mixed state?
        D = log2(2^n Tr(rho^2)) with rho = mean of |phi(x)><phi(x)| (Petz-Renyi-2 divergence from I/2^n)
        D close to 0: the average state carries no information, two classes of this kind have the same average state
        trace_distance = ||rho_A - rho_B||_1/2 of the average states of two classes: no measurement separates them better

References: G. Li et al., NeurIPS 2022, arXiv:2206.08273 (concentration of data encodings)
"""
import numpy as np

def encoding_states(X, encoding):
    """(samples, 2^n) amplitudes; encoding: function sample -> circuit"""
    return np.array([np.asarray(encoding(x).amplitude) for x in X])

def encoding_concentration(X, encoding, labels=None):
    """dict: divergence (0 = maximally mixed, n = one pure state), purity, and with two classes trace_distance"""
    states = encoding_states(X, encoding)
    N, dim = states.shape
    gram = np.abs(states.conj() @ states.T)**2               # Tr rho^2 = mean of the fidelities
    purity = float(gram.mean())
    out = {'qubits': int(np.log2(dim)), 'divergence': float(np.log2(dim*purity)), 'purity': purity}
    # the diagonal alone gives 1/N: with few samples the purity cannot be smaller
    out['divergence_unbiased'] = float(np.log2(max(dim*(gram.sum() - np.trace(gram))/(N*(N - 1)), 1e-300))) if N > 1 else None
    if labels is not None:
        labels = np.asarray(labels)
        classes = np.unique(labels)
        if len(classes) != 2:
            raise ValueError("two classes are needed")
        a, b = (states[labels == c] for c in classes)
        delta = a.T @ a.conj()/len(a) - b.T @ b.conj()/len(b)
        out['trace_distance'] = float(np.abs(np.linalg.eigvalsh(delta)).sum()/2)
    return out

def encoding_cost(circuit):
    """dict: qubits, gates, cnot, two_qubit_depth of the gate log
    cnot: exact minimum for every two-qubit gate; a one-qubit gate with k >= 2 controls counts 12 (k - 1) + 2 (Toffoli
    ladder, which needs k - 1 more qubits); every gate of the log is one step of the depth"""
    from Qsun.Qcompiler.Qgate_tools import Gate, as_log, circuit_metrics
    n, log = as_log(circuit)
    cnot, rest = 0, []
    for entry in log:
        gate = entry if isinstance(entry, Gate) else Gate(entry)
        controls = gate.extras[0].get('controls', 0) if gate.extras and isinstance(gate.extras[0], dict) else 0
        if gate.name == 'U' and controls >= 2 and len(gate.qubits) == controls + 1:
            cnot += 12*(controls - 1) + 2
        else:
            rest.append(entry)
    m = circuit_metrics(log)
    return {'qubits': n, 'gates': m['gates'], 'cnot': cnot + circuit_metrics(rest)['cx'],
            'two_qubit_depth': m['two_qubit_depth']}
