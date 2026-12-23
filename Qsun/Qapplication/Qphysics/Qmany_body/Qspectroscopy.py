# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Spectra from time correlations (neutron scattering, Green functions)
    C(t) = <psi| A(t) B |psi>, A(t) = U^dag A U:  prepare (|0>|psi> + |1> B|psi>)/sqrt(2) with one controlled Pauli string,
        evolve, and measure X x A and Y x A:  C = <X A> + i <Y A>   (the evolution is not controlled)
    dynamical structure factor of a chain: S(q, w) = 1/(2 pi n) int dt e^{i w t} W(t) <O_q(t)^dag O_q>,  O_q = sum_j e^{i q j} O_j
        W(t) = exp(-(eta t)^2/2): every excitation energy becomes a Gaussian peak of standard deviation eta
        peaks at the energies of the excitations with momentum q; int S(q, w) dw = <O_q^dag O_q>/n

References: F. Baez et al., Proc. Natl. Acad. Sci. 117, 26123 (2020) (dynamical structure factors on quantum simulators);
            R. Somma et al., Phys. Rev. A 65, 042323 (2002) (correlations with one ancilla)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import H
from Qsun.Qapplication.Qoptimization.Qansatz import PauliOperator, pauli_action
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import time_evolution, trotter_circuit
from Qsun.Qapplication.Qphysics.Qmany_body.Qscrambling import _controlled_pauli

def time_correlation(hamiltonian, psi, A, B, t, n_steps=None):
    """complex <psi|A(t) B|psi> for Pauli strings A and B"""
    psi = np.asarray(psi, dtype=complex)
    (ta, pa), (tb, pb) = pauli_action(A), pauli_action(B)
    right = time_evolution(hamiltonian, (psi*pb)[tb], t, n_steps)
    return complex(np.vdot(time_evolution(hamiltonian, psi, t, n_steps), (right*pa)[ta]))

def correlation_circuit(hamiltonian, psi, A, B, t, n_steps=10):
    """(circuit, C): n + 1 qubits, C = <X A> + i <Y A> with X and Y on qubit 0"""
    from Qsun.Qmeas import pauli_string_expectation
    psi = np.asarray(psi, dtype=complex)
    start = np.concatenate([psi/np.linalg.norm(psi), np.zeros(len(psi))]).astype(complex)
    circuit = Wavefunction(None, start)
    H(circuit, 0)
    _controlled_pauli(circuit, 0, B, 1)
    trotter_circuit(circuit, hamiltonian, t, n_steps, 2, 1)
    return circuit, complex(pauli_string_expectation(circuit, 'X' + A), pauli_string_expectation(circuit, 'Y' + A))

def structure_factor(hamiltonian, psi, momenta, frequencies, operator='Z', eta=0.1, n_steps=None):
    """array S(q, w) (momenta, frequencies); operator: one-qubit Pauli letter O_j; eta: width of the peaks
    n_steps: Trotter steps per time step (default: exact evolution)
    Updated on Wednesday Dec 23, 2026: also right for a state that is not an eigenstate (real part of the formula): the
    negative times are computed too"""
    psi = np.asarray(psi, dtype=complex)
    n, w = int(np.log2(len(psi))), np.asarray(frequencies, dtype=float)
    norm = 2*sum(abs(c) for c, _ in hamiltonian)
    dt = np.pi/(norm + np.max(np.abs(w)) + 8*eta)            # no aliasing: all the frequencies are below the limit
    times = dt*np.arange(int(np.ceil(7/(eta*dt))) + 1)
    actions = [pauli_action('I'*j + operator + 'I'*(n - 1 - j)) for j in range(n)]
    def apply(v, q):
        return sum(np.exp(1j*q*j)*(v*phase)[target] for j, (target, phase) in enumerate(actions))
    def correlations(step):                                  # <psi|O_q(t)^dag O_q|psi>, t = 0, step, 2 step, ...
        states = np.array([psi] + [apply(psi, q) for q in momenta])
        C = np.zeros((len(momenta), len(times)), dtype=complex)
        for k in range(len(times)):
            if k:
                states = time_evolution(hamiltonian, states, step, n_steps)
            for i, q in enumerate(momenta):
                C[i, k] = np.vdot(apply(states[0], q), states[i + 1])
        return C
    C = correlations(dt)
    Hpsi = PauliOperator(hamiltonian).apply(psi)
    energy = np.vdot(psi, Hpsi)/np.vdot(psi, psi)
    if np.linalg.norm(Hpsi - energy*psi) > 1e-6*max(norm, 1e-300)*np.linalg.norm(psi):      # not an eigenstate
        C = (C + correlations(-dt).conj())/2
    weight = np.exp(-(eta*times)**2/2)*np.where(times == 0, 0.5, 1.0)*dt
    return (np.exp(1j*np.outer(w, times)) @ (weight*C).T).T.real/(np.pi*n)       # t < 0: complex conjugate
