# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Lattice Schwinger model: quantum electrodynamics in 1 + 1 dimensions (confinement, string breaking)
    staggered fermions on N sites (even: particle of charge +1 or empty, odd: antiparticle of charge -1 or empty), open boundary
    H = w sum_n (s+_n s-_{n+1} + h.c.) + m/2 sum_n (-1)^n Z_n + J sum_n L_n^2,   w = 1/(2a), J = g^2 a/2
    Gauss law L_n - L_{n-1} = q_n + Q_n removes the gauge field:  L_n = l0 + sum_{k <= n} (q_k + Q_k),  q_k = (Z_k + (-1)^k)/2
    Q_k: static external charges; l0: background field (theta angle: l0 = theta/(2 pi))
    With Q = +1 and -1 at a distance d, the energy grows as J d (string tension) until a pair is created that screens the charges

References: E. A. Martinez et al., Nature 534, 516 (2016) (this encoding, pair creation with trapped ions);
            Y. Liu et al., arXiv:2411.15443 (2024) (string breaking); S. Grieninger, M. J. Savage, N. A. Zemlevskiy,
            arXiv:2601.08825 (2026); E. O. Rosanowski et al., arXiv:2510.26951 (2025) (SKQD, 20 qubits and more)
"""
import numpy as np
from Qsun.Qwave import basis_bits
from Qsun.Qapplication.Qphysics.Qmany_body.Qkrylov import subspace_ground_state
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import basis_state, time_evolution

class SchwingerModel:
    def __init__(self, sites, mass=0.5, hopping=1.0, coupling=1.0, background=0.0, charges=None):
        """hopping: w, coupling: J, background: l0, charges: {site: static charge}"""
        if sites < 2 or sites % 2:
            raise ValueError("an even number of sites is needed")
        self.sites, self.mass, self.hopping, self.coupling = sites, float(mass), float(hopping), float(coupling)
        self.background = float(background)
        self.charges = np.zeros(sites)
        for site, Q in (charges or {}).items():
            if not 0 <= site < sites:
                raise ValueError("the static charges must be on the lattice")
            self.charges[site] = Q
        self.sign = (-1.0)**np.arange(sites)

    def hamiltonian(self):
        """list of Pauli terms"""
        N, terms = self.sites, {}
        def add(c, letters):
            word = ''.join(letters.get(q, 'I') for q in range(N))
            terms[word] = terms.get(word, 0.0) + c
        for n in range(N - 1):
            for letter in 'XY':
                add(self.hopping/2, {n: letter, n + 1: letter})
        for n in range(N):
            add(self.mass/2*self.sign[n], {n: 'Z'})
        for n in range(N - 1):                               # L_n = c + sum_{k <= n} Z_k/2
            c = self.background + np.sum(self.charges[:n + 1]) + np.sum(self.sign[:n + 1])/2
            add(self.coupling*(c**2 + (n + 1)/4), {})
            for k in range(n + 1):
                add(self.coupling*c, {k: 'Z'})
                for l in range(k):
                    add(self.coupling/2, {k: 'Z', l: 'Z'})
        return [(c, p) for p, c in terms.items() if abs(c) > 1e-14] or [(0.0, 'I'*N)]

    # ---- states
    def vacuum(self):
        """bitstring without particles: 1010..."""
        return '10'*(self.sites//2)

    def pair(self, first, second):
        """bitstring with a particle and an antiparticle on two sites of different parity"""
        if (first - second) % 2 == 0:
            raise ValueError("a pair needs one even and one odd site")
        bits = list(self.vacuum())
        for site in (first, second):
            if not 0 <= site < self.sites:
                raise ValueError("site out of range")
            bits[site] = '0' if bits[site] == '1' else '1'
        return ''.join(bits)

    def sector(self, charge=0):
        """basis states (integers) with a given total dynamical charge"""
        z = 1 - 2*basis_bits(self.sites).astype(float)
        return np.flatnonzero(np.abs(np.sum(z + self.sign, axis=1)/2 - charge) < 1e-9)

    # ---- observables: probabilities -> values
    def _z(self, psi):
        p = np.abs(np.asarray(psi))**2
        return (p/p.sum()) @ (1 - 2*basis_bits(self.sites).astype(float))

    def charge(self, psi):
        """<q_n>"""
        return (self._z(psi) + self.sign)/2

    def electric_field(self, psi):
        """<L_n> on the N - 1 links"""
        return self.background + np.cumsum(self.charge(psi) + self.charges)[:-1]

    def particle_density(self, psi):
        """mean number of particles and antiparticles per site, 0 in the bare vacuum"""
        return float(np.mean(1 + self.sign*self._z(psi))/2)

    # ---- physics
    def ground_state(self, charge=0):
        """(energy, state vector) in the sector of a given dynamical charge (exact diagonalization)"""
        r = subspace_ground_state(self.hamiltonian(), self.sector(charge), 4000)
        psi = np.zeros(2**self.sites, dtype=complex)
        for bits, a in r['state'].items():
            psi[int(bits, 2)] = a
        return r['energy'], psi

    def evolve(self, state, times, steps_per_unit=None):
        """dict: field (times, links), charge (times, sites), density (times), states; state: bitstring or vector
        steps_per_unit: Trotter steps per unit of time (default: exact evolution); the total charge is conserved by both"""
        psi = basis_state(state) if isinstance(state, str) else np.asarray(state, dtype=complex)
        now, H, states = 0.0, self.hamiltonian(), []
        for t in times:
            if t != now:
                steps = None if steps_per_unit is None else max(1, int(np.ceil(abs(t - now)*steps_per_unit)))
                psi, now = time_evolution(H, psi, t - now, steps), t
            states.append(psi)
        return {'field': np.array([self.electric_field(v) for v in states]), 'charge': np.array([self.charge(v) for v in states]),
                'density': np.array([self.particle_density(v) for v in states]), 'states': np.array(states)}

    def static_potential(self, distances, start=None):
        """dict: energy V(d) of two static charges +1 and -1 at distance d minus the vacuum energy,
        and field: the mean field between them
        distances: odd numbers, and start (site of the charge +1, default: near the centre): an even site. With this choice
        no static charge can be screened by a particle on its own site"""
        def model(charges):
            return SchwingerModel(self.sites, self.mass, self.hopping, self.coupling, self.background, charges)
        E0, energies, fields = model({}).ground_state()[0], [], []
        for d in distances:
            i = (self.sites - d)//4*2 if start is None else start
            if d < 1 or d % 2 == 0 or i % 2 or i < 0 or i + d >= self.sites:
                raise ValueError("an odd distance that fits on the lattice, from an even site, is needed")
            system = model({i: 1, i + d: -1})
            E, psi = system.ground_state()
            energies.append(E - E0)
            fields.append(float(np.mean(system.electric_field(psi)[i:i + d])))
        return {'energy': np.array(energies), 'field': np.array(fields)}
