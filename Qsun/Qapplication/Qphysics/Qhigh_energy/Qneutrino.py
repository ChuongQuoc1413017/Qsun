# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Collective neutrino oscillations (supernovae, two flavours: |0> = electron neutrino, |1> = the other flavour)
    H = sum_i omega_i/2 (sin(2 theta) X_i - cos(2 theta) Z_i) + mu/(2N) sum_{i<j} (1 - cos theta_ij) (X_i X_j + Y_i Y_j + Z_i Z_j)
    omega = delta m^2/(2E): vacuum oscillation; mu: forward scattering between neutrinos, all pairs are coupled, so the neutrinos
    become entangled and mean-field theory fails
    without interaction: P(e -> e) = 1 - sin^2(2 theta) sin^2(omega t/2)

References: B. Hall et al., Phys. Rev. D 104, 063009 (2021) (quantum simulation, this Hamiltonian);
            L. Spagnoli et al., arXiv:2503.00607 (2025) (three flavours); K. Bleau et al., arXiv:2604.07452 (2026)
"""
import numpy as np
from Qsun.Qwave import basis_bits
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import basis_state, time_evolution

class NeutrinoSystem:
    def __init__(self, omega, mu=1.0, directions=None, mixing_angle=0.1):
        """omega: one frequency per neutrino; mu: strength of the interaction; directions: angles of the momenta in a
        plane (default: isotropic average, 1 - cos theta_ij = 1); mixing_angle: theta"""
        self.omega = np.atleast_1d(np.asarray(omega, dtype=float))
        self.n, self.mu, self.mixing_angle = len(self.omega), float(mu), float(mixing_angle)
        self.pairs = np.ones((self.n, self.n))
        if directions is not None:
            angle = np.asarray(directions, dtype=float)
            if len(angle) != self.n:
                raise ValueError("one direction per neutrino is needed")
            self.pairs = 1 - np.cos(angle[:, None] - angle)

    def hamiltonian(self):
        word = lambda letters: ''.join(letters.get(q, 'I') for q in range(self.n))
        s, c = np.sin(2*self.mixing_angle), np.cos(2*self.mixing_angle)
        terms = [(w/2*s, word({i: 'X'})) for i, w in enumerate(self.omega)]
        terms += [(-w/2*c, word({i: 'Z'})) for i, w in enumerate(self.omega)]
        for i in range(self.n):
            for j in range(i + 1, self.n):
                terms += [(self.mu/(2*self.n)*self.pairs[i, j], word({i: a, j: a})) for a in 'XYZ']
        return [x for x in terms if x[0] != 0] or [(0.0, 'I'*self.n)]

    def evolve(self, flavours, times, steps_per_unit=None):
        """dict: electron (times, neutrinos) = probability of the electron flavour, entropy (times, neutrinos) = entanglement
        entropy of every neutrino in bits, states; flavours: string of 'e' and 'x'"""
        if len(flavours) != self.n or set(flavours) - {'e', 'x'}:
            raise ValueError("flavours: one letter 'e' or 'x' per neutrino")
        psi, now, H = basis_state(flavours.replace('e', '0').replace('x', '1')), 0.0, self.hamiltonian()
        electron, entropy, states = [], [], []
        for t in times:
            if t != now:
                steps = None if steps_per_unit is None else max(1, int(np.ceil(abs(t - now)*steps_per_unit)))
                psi, now = time_evolution(H, psi, t - now, steps), t
            electron.append((np.abs(psi)**2) @ (1 - basis_bits(self.n).astype(float)))
            row = []
            for q in range(self.n):
                a = np.moveaxis(psi.reshape([2]*self.n), q, 0).reshape(2, -1)
                w = np.linalg.eigvalsh(a @ a.conj().T)
                w = w[w > 1e-15]
                row.append(float(-np.sum(w*np.log2(w))))
            entropy.append(row)
            states.append(psi)
        return {'electron': np.array(electron), 'entropy': np.clip(entropy, 0, 1), 'states': np.array(states)}
