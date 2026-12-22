# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Quantum information scrambling: out-of-time-order correlators (OTOC)
    C_{2k}(t) = <(B(t) M)^{2k}>,  B(t) = U^dag B U,  U = exp(-i H t),  B and M Pauli strings on different places
    k = 1: C = 1 while B(t) and M commute, and it falls when the operator B has spread to M: butterfly velocity
    k = 2: the second-order OTOC measured on 65 and 103 superconducting qubits in 2025 (interference of Pauli paths)
    the correlator needs evolution backwards in time (U^dag): easy for a quantum computer
    circuit: Hadamard test where only the Pauli gates B and M are controlled, since U^dag U = 1 without them

References: D. A. Abanin et al. (Google Quantum AI and collaborators), arXiv:2506.10191 (2025);
            B. Swingle et al., Phys. Rev. A 94, 040302 (2016) (measurement protocol)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import CNOT, CPhase, H, S, Phase
from Qsun.Qapplication.Qoptimization.Qansatz import pauli_action
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import time_evolution, trotter_circuit

def _states(state, n, samples, seed):
    if isinstance(state, str) and state == 'infinite':       # random states: error 1/sqrt(samples 2^n)
        rng = np.random.default_rng(seed)
        psi = rng.normal(size=(samples, 2**n)) + 1j*rng.normal(size=(samples, 2**n))
        return psi/np.linalg.norm(psi, axis=1, keepdims=True)
    psi = np.asarray(state, dtype=complex)
    if psi.shape != (2**n,):
        raise ValueError("the state needs 2^n amplitudes, or 'infinite'")
    return psi[None]/np.linalg.norm(psi)

def otoc(hamiltonian, B, M, t, state='infinite', order=1, n_steps=None, samples=4, seed=0):
    """complex C_{2 order}(t); state: vector, or 'infinite' (infinite temperature, estimated with random states)
    n_steps: number of Trotter steps (default: exact evolution)"""
    n = len(M)
    if len(B) != n or order < 1:
        raise ValueError("B and M need one letter per qubit, order >= 1")
    (tb, pb), (tm, pm) = pauli_action(B), pauli_action(M)
    psi = _states(state, n, samples, seed)
    v = psi
    for _ in range(2*order):
        v = time_evolution(hamiltonian, (v*pm)[:, tm], t, n_steps)
        v = time_evolution(hamiltonian, (v*pb)[:, tb], -t, n_steps)
    return complex(np.sum(psi.conj()*v)/len(psi))

def _controlled_pauli(circuit, control, pauli, offset):
    for q, c in enumerate(pauli):
        q += offset
        if c == 'X':
            CNOT(circuit, control, q)
        elif c == 'Z':
            CPhase(circuit, control, q, np.pi)
        elif c == 'Y':                                       # S X S^dag
            Phase(circuit, q, -np.pi/2)
            CNOT(circuit, control, q)
            S(circuit, q)

def otoc_circuit(hamiltonian, B, M, t, state, order=1, n_steps=10):
    """circuit on n + 1 qubits: C = <X> + i <Y> of qubit 0; return (circuit, C)"""
    n = len(M)
    psi = np.zeros(2**(n + 1), dtype=complex)
    psi[:2**n] = _states(state, n, 1, 0)[0]
    circuit = Wavefunction(None, psi)
    H(circuit, 0)
    for _ in range(2*order):
        _controlled_pauli(circuit, 0, M, 1)
        trotter_circuit(circuit, hamiltonian, t, n_steps, 2, 1)
        _controlled_pauli(circuit, 0, B, 1)
        trotter_circuit(circuit, hamiltonian, -t, n_steps, 2, 1)
    a = np.array(circuit.amplitude).reshape(2, -1)
    return circuit, complex(2*np.vdot(a[0], a[1]))

def scrambling_map(hamiltonian, times, source=0, B='Z', M='X', state='infinite', n_steps=None, samples=2, seed=0):
    """dict: otoc = array (times, qubits) of Re C for M on `source` and B on every qubit;
    front = first time where C < 1/2 for each qubit (nan: never), velocity = fitted sites per unit of time
    n_steps: Trotter steps between two times, and for every evolution backwards (default: exact evolution)"""
    n = len(hamiltonian[0][1])
    (tm, pm), psi = pauli_action('I'*source + M + 'I'*(n - 1 - source)), _states(state, n, samples, seed)
    actions = [pauli_action('I'*q + B + 'I'*(n - 1 - q)) for q in range(n)]
    pair, now, C = np.array([psi, (psi*pm)[:, tm]]), 0.0, []         # C = <B(t) psi|M B(t) M|psi>
    for t in times:
        pair, now = time_evolution(hamiltonian, pair, t - now, n_steps) if t != now else pair, t
        back = np.array([(pair*phase)[..., target] for target, phase in actions])
        back = time_evolution(hamiltonian, back, -t, n_steps) if t else back
        C.append(np.sum(back[:, 0].conj()*(back[:, 1]*pm)[..., tm], axis=(1, 2)).real/len(psi))
    C = np.array(C)
    front = np.array([times[np.argmax(c < 0.5)] if np.any(c < 0.5) else np.nan for c in C.T], dtype=float)
    d = np.abs(np.arange(n) - source)
    keep = np.isfinite(front) & (d > 0)
    slope = np.polyfit(d[keep], front[keep], 1)[0] if len(set(d[keep])) > 1 else np.nan
    return {'otoc': C, 'front': front, 'velocity': float(1/slope) if slope > 0 else float('nan')}
