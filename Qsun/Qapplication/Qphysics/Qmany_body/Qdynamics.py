# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Real-time dynamics of many-body systems, H = [(coefficient, 'pauli string'), ...]
    trotter_circuit : product formula for exp(-i H t) with Qsun gates, optionally controlled by one qubit
    time_evolution  : exp(-i H t)|psi>: exact (n_steps=None) or product formula, without building a matrix
    observables_in_time : expectation values after a quench
    multi_product_expectation : several short circuits with k_1 < k_2 < ... steps instead of a deep one; the expectation values
                      are combined with the weights of Richardson extrapolation (error O(t^{2m + 1}) terms cancelled)

References: A. M. Childs et al., Phys. Rev. X 11, 011020 (2021) (Trotter error);
            G. S. Hartnett et al., arXiv:2605.04025 (2026) (Fermi-Hubbard dynamics on a quantum processor);
            G. H. Low, V. Kliuchnikov, N. Wiebe, arXiv:1907.11679 (2019) (multi-product formulas)
"""
import numpy as np
from Qsun.Qgates import CNOT, CRZ, H, RX, RZ
from Qsun.Qapplication.Qoptimization.Qansatz import PauliOperator, pauli_action
from Qsun.Qapplication.Qphysics.Qproduct_formulas import evolve_exact, multi_product_weights, product_formula
from Qsun.Qapplication.Qphysics.Qpde.Qtransitions import transition_rotation

def _real_terms(hamiltonian):
    terms = [(complex(c), p.upper()) for c, p in hamiltonian]
    if not terms or any(abs(c.imag) > 1e-12*max(abs(c), 1) for c, _ in terms):
        raise ValueError("the Hamiltonian needs at least one term, with real coefficients")
    if len({len(p) for _, p in terms}) != 1:
        raise ValueError("all the Pauli strings must have the same length")
    return [(c.real, p) for c, p in terms]

def basis_state(bits):
    """state vector of a bitstring"""
    psi = np.zeros(2**len(bits), dtype=complex)
    psi[int(bits, 2)] = 1.0
    return psi

def pauli_evolution(circuit, pauli, angle, offset=0, control=None):
    """exp(-i angle P), P a full Pauli string whose first letter acts on the qubit `offset`; control: optional qubit"""
    qubits = [q + offset for q, c in enumerate(pauli) if c != 'I']
    if not qubits:
        transition_rotation(circuit, [], '', '', angle, 0.0, [] if control is None else [control])
        return
    letters = [c for c in pauli if c != 'I']
    for c, q in zip(letters, qubits):
        if c == 'X':
            H(circuit, q)
        elif c == 'Y':
            RX(circuit, q, np.pi/2)
    for a, b in zip(qubits, qubits[1:]):
        CNOT(circuit, a, b)
    if control is None:
        RZ(circuit, qubits[-1], 2*angle)
    else:
        CRZ(circuit, control, qubits[-1], 2*angle)
    for a, b in reversed(list(zip(qubits, qubits[1:]))):
        CNOT(circuit, a, b)
    for c, q in zip(letters, qubits):
        if c == 'X':
            H(circuit, q)
        elif c == 'Y':
            RX(circuit, q, -np.pi/2)

def trotter_circuit(circuit, hamiltonian, t, n_steps=1, order=2, offset=0, control=None):
    """add exp(-i H t) to the circuit (product formula)"""
    terms = _real_terms(hamiltonian)
    for k, x in product_formula(len(terms), n_steps, order):
        pauli_evolution(circuit, terms[k][1], terms[k][0]*x*t, offset, control)
    return circuit

def time_evolution(hamiltonian, psi, t, n_steps=None, order=2):
    """exp(-i H t)|psi>: exact when n_steps is None, otherwise the state given by trotter_circuit
    psi: one state, or several states (last axis = 2^n)"""
    terms, psi = _real_terms(hamiltonian), np.array(psi, dtype=complex)
    if psi.shape[-1] != 2**len(terms[0][1]):
        raise ValueError("the state and the Hamiltonian have different numbers of qubits")
    if n_steps is None:
        constant = sum(c for c, p in terms if set(p) == {'I'})
        terms = [x for x in terms if set(x[1]) != {'I'} and x[0] != 0]
        if terms:
            psi = evolve_exact(PauliOperator(terms).apply, psi, t, sum(abs(c) for c, _ in terms))
        return np.exp(-1j*constant*t)*psi
    actions = [pauli_action(p) for _, p in terms]
    for k, x in product_formula(len(terms), n_steps, order):
        angle, (target, phase) = terms[k][0]*x*t, actions[k]
        psi = np.cos(angle)*psi - 1j*np.sin(angle)*(psi*phase)[..., target]
    return psi

def expectation_values(psi, observables):
    """real expectation values of observables given as Pauli strings or Hamiltonians"""
    out = []
    for O in observables:
        operator = PauliOperator([(1.0, O)] if isinstance(O, str) else O)
        out.append(float(np.vdot(psi, operator.apply(psi)).real))
    return np.array(out)

def observables_in_time(hamiltonian, psi, times, observables, steps_per_unit=None, order=2):
    """array (times, observables); times: increasing; steps_per_unit=None: exact evolution"""
    times, out, now = np.asarray(times, dtype=float), [], 0.0
    if np.any(np.diff(times) < 0):
        raise ValueError("the times must be increasing")
    for t in times:
        if t != now:
            steps = None if steps_per_unit is None else max(1, int(np.ceil(abs(t - now)*steps_per_unit)))
            psi, now = time_evolution(hamiltonian, psi, t - now, steps, order), t
        out.append(expectation_values(psi, observables))
    return np.array(out)

def multi_product_expectation(hamiltonian, psi, observables, t, steps=(1, 2, 3)):
    """dict: values (combined), single (one row per number of steps), weights
    the shot noise is multiplied by about sum |weights|"""
    weights = multi_product_weights(steps)
    single = np.array([expectation_values(time_evolution(hamiltonian, psi, t, k, 2), observables) for k in steps])
    return {'values': weights @ single, 'single': single, 'weights': weights}
