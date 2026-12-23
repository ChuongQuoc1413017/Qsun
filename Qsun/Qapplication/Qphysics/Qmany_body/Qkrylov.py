# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Ground states from time evolution: Krylov quantum diagonalization
    states |psi_k> = exp(-i k H dt)|psi_0>, k = 0..D-1; the energy error falls exponentially with D
    krylov_diagonalization : KQD, the matrices S_jk = <psi_j|psi_k> and H_jk = <psi_j|H|psi_k> are measured (Hadamard tests), then
        the generalized eigenvalue problem H v = E S v is solved classically; small eigenvalues of S are removed
    sample_krylov          : SKQD, the states are measured in the computational basis; H is diagonalized classically in the
        subspace of the bitstrings that were seen. The energy is always an upper bound, also with noise; good for ground
        states with few important bitstrings. No Hadamard test
    subspace_ground_state  : the classical part alone, for bitstrings of any origin (hardware samples, up to 62 qubits)

References: N. Yoshioka et al., Nat. Commun. 16, 5014 (2025) (KQD on a quantum processor);
            J. Yu et al., arXiv:2501.09702 (2025) (SKQD); W. Kirby et al., arXiv:2603.03496 (2026) (49 qubits)
"""
import numpy as np
from Qsun.Qapplication.Qoptimization.Qansatz import PauliOperator
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import _real_terms, time_evolution

def krylov_states(hamiltonian, psi, dimension, dt=None, n_steps=None):
    """(array of states, dt); default dt = pi/(sum of |coefficients|), n_steps: Trotter steps per dt (default: exact)"""
    terms = _real_terms(hamiltonian)
    if dimension < 1:
        raise ValueError("the dimension must be at least 1")
    if dt is None:
        width = sum(abs(c) for c, p in terms if set(p) != {'I'})
        dt = np.pi/width if width > 0 else 1.0
    psi = np.asarray(psi, dtype=complex)
    states = [psi/np.linalg.norm(psi)]
    for _ in range(dimension - 1):
        states.append(time_evolution(terms, states[-1], dt, n_steps))
    return np.array(states), float(dt)

def krylov_diagonalization(hamiltonian, psi, dimension=8, dt=None, n_steps=None, shots=None, threshold=None, seed=None):
    """dict: energy, energies (dimensions 1, 2, ..., D), rank (kept directions), dt
    shots: runs per matrix element (Gaussian noise of the Hadamard tests; default: exact values)
    threshold: eigenvalues of S below threshold*D are removed; default 1e-12, or 3/sqrt(shots) with noise
    (the largest one is always kept)"""
    states, dt = krylov_states(hamiltonian, psi, dimension, dt, n_steps)
    terms = _real_terms(hamiltonian)
    S = states.conj() @ states.T
    M = states.conj() @ PauliOperator(terms).apply(states).T
    M = (M + M.conj().T)/2
    if shots is not None:
        rng, D = np.random.default_rng(seed), len(S)
        for A, size in ((S, 1.0), (M, sum(abs(c) for c, _ in terms))):
            e = np.triu(rng.normal(size=(D, D)) + 1j*rng.normal(size=(D, D)), 1)*size/np.sqrt(shots)
            A += e + e.conj().T
    threshold = (1e-12 if shots is None else 3/np.sqrt(shots)) if threshold is None else threshold
    energies, rank = [], 0
    for d in range(1, dimension + 1):
        w, V = np.linalg.eigh(S[:d, :d])
        keep = w > threshold*d
        keep[-1] = True                                      # few shots: at least the largest direction
        T = V[:, keep]/np.sqrt(w[keep])
        energies.append(float(np.linalg.eigvalsh(T.conj().T @ M[:d, :d] @ T)[0]))
        rank = int(keep.sum())
    return {'energy': energies[-1], 'energies': np.array(energies), 'rank': rank, 'dt': dt}

def subspace_ground_state(hamiltonian, bitstrings, max_dimension=3000):
    """dict: energy (upper bound), state {bitstring: amplitude}, dimension; bitstrings: strings or integers"""
    terms = _real_terms(hamiltonian)
    n = len(terms[0][1])
    if n > 62:
        raise ValueError("at most 62 qubits")
    index = np.unique([int(b, 2) if isinstance(b, str) else int(b) for b in bitstrings]).astype(np.int64)
    d = len(index)
    if d == 0 or d > max_dimension:
        raise ValueError(f"between 1 and {max_dimension} different bitstrings are needed, not {d}")
    mask = lambda p, letters: sum(1 << (n - 1 - q) for q, c in enumerate(p) if c in letters)
    M = np.zeros((d, d), dtype=complex)
    for c, p in terms:                                       # P|x> = i^{number of Y} (-1)^{x . z} |x xor flip>
        target = index ^ mask(p, 'XY')
        row = np.minimum(np.searchsorted(index, target), d - 1)
        found = np.flatnonzero(index[row] == target)
        parity = index & mask(p, 'YZ')
        for s in (32, 16, 8, 4, 2, 1):
            parity = parity ^ (parity >> s)
        np.add.at(M, (row[found], found), c*1j**p.count('Y')*(1 - 2*(parity[found] & 1)))
    w, V = np.linalg.eigh(M.real if not np.any(M.imag) else M)                 # real matrices are 4 times faster
    return {'energy': float(w[0]), 'state': {format(i, f'0{n}b'): a for i, a in zip(index.tolist(), V[:, 0])}, 'dimension': d}

def sample_krylov(hamiltonian, psi, dimension=8, shots=1000, dt=None, n_steps=None, seed=None, max_dimension=3000):
    """dict: energy, energies (after 1, 2, ..., D states), dimension (number of bitstrings), state, dt
    shots: measurements of every Krylov state"""
    states, dt = krylov_states(hamiltonian, psi, dimension, dt, n_steps)
    rng, seen, energies = np.random.default_rng(seed), np.zeros(0, dtype=np.int64), []
    for v in states:
        p = np.abs(v)**2
        seen = np.union1d(seen, rng.choice(len(p), shots, p=p/p.sum()))
        result = subspace_ground_state(hamiltonian, seen, max_dimension)
        energies.append(result['energy'])
    return dict(result, energies=np.array(energies), dt=dt)
