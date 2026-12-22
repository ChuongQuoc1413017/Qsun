# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Z2 lattice gauge theory in 1 + 1 dimensions, with the gauge field kept on the links
    qubits: site 0, link 0, site 1, link 1, ..., site N - 1  (2N - 1 qubits), n_i = (1 - Z_i)/2 particles (hard-core)
    H = -t sum_i (s+_i Z_{i,i+1} s-_{i+1} + h.c.) - h sum_i X_{i,i+1} + m sum_i n_i
    Gauss law: G_i = X_{i-1,i} (-1)^{n_i} X_{i,i+1} commutes with H; physical states: G_i = 1 for all i
    a flipped link (X = -1) costs 2h: two particles are joined by a string of energy 2 h d (confinement)

Reference: A. De et al., Nat. Phys. (2026), arXiv:2410.13815 (string breaking in a Z2 gauge theory with trapped ions);
           C. Schweizer et al., Nat. Phys. 15, 1168 (2019) (Z2 gauge fields with atoms)
"""
import numpy as np
from Qsun.Qwave import basis_bits
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import expectation_values

class Z2GaugeTheory:
    def __init__(self, sites, hopping=1.0, field=0.5, mass=0.0):
        """hopping: t, field: h (string tension 2h), mass: m"""
        if sites < 2:
            raise ValueError("at least two sites are needed")
        self.sites, self.qubit_num = sites, 2*sites - 1
        self.hopping, self.field, self.mass = float(hopping), float(field), float(mass)

    def _word(self, letters):
        return ''.join(letters.get(q, 'I') for q in range(self.qubit_num))

    def hamiltonian(self):
        terms = []
        for i in range(self.sites - 1):
            for c in 'XY':                                   # s+ s- + h.c. = (XX + YY)/2
                terms.append((-self.hopping/2, self._word({2*i: c, 2*i + 1: 'Z', 2*i + 2: c})))
        terms += [(-self.field, self._word({2*i + 1: 'X'})) for i in range(self.sites - 1)]
        if self.mass:
            terms.append((self.mass*self.sites/2, self._word({})))
            terms += [(-self.mass/2, self._word({2*i: 'Z'})) for i in range(self.sites)]
        return terms

    def gauss_operators(self):
        """Pauli strings G_i"""
        out = []
        for i in range(self.sites):
            letters = {2*i: 'Z'}
            if i > 0:
                letters[2*i - 1] = 'X'
            if i < self.sites - 1:
                letters[2*i + 1] = 'X'
            out.append(self._word(letters))
        return out

    def state(self, particles):
        """physical state with particles on the given sites (even number) and the strings between them"""
        particles = sorted(int(i) for i in particles)
        if len(particles) % 2 or len(set(particles)) != len(particles) or any(not 0 <= i < self.sites for i in particles):
            raise ValueError("an even number of different sites is needed (Gauss law)")
        psi, string = np.array([1.0]), 1
        for i in range(self.sites):
            occupied = i in particles
            string = -string if occupied else string
            psi = np.kron(psi, [0, 1] if occupied else [1, 0])
            if i < self.sites - 1:
                psi = np.kron(psi, np.array([1, string])/np.sqrt(2))
        return psi.astype(complex)

    def observables(self, psi):
        """dict: density <n_i>, string (probability of a flipped link), gauss <G_i>"""
        words = [self._word({2*i: 'Z'}) for i in range(self.sites)], [self._word({2*i + 1: 'X'}) for i in range(self.sites - 1)]
        return {'density': (1 - expectation_values(psi, words[0]))/2, 'string': (1 - expectation_values(psi, words[1]))/2,
                'gauss': expectation_values(psi, self.gauss_operators())}

    def distance(self, psi):
        """mean distance between two particles (probability weighted, states with two particles)"""
        bits = basis_bits(self.qubit_num)[:, ::2]
        p = np.abs(np.asarray(psi))**2*(bits.sum(axis=1) == 2)
        first, last = np.argmax(bits, axis=1), self.sites - 1 - np.argmax(bits[:, ::-1], axis=1)
        if p.sum() < 1e-12:
            raise ValueError("the state has no component with two particles")
        return float(p @ (last - first)/p.sum())
