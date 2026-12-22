# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Fermionic models for variational eigensolvers (Jordan-Wigner, orbitals alternate spin up and spin down)
    fermi_hubbard     : H = -t sum (c_i^dag c_j + h.c.) + U sum n_i,up n_i,down on a chain (two qubits per site)
    hydrogen_molecule : H2 in the STO-3G basis at the bond length 0.7414 Angstrom, 4 qubits, energies in Hartree
    number_operator   : number of particles

References: P. J. J. O'Malley et al., Phys. Rev. X 6, 031007 (2016); J. D. Whitfield, J. Biamonte, A. Aspuru-Guzik,
            Mol. Phys. 109, 735 (2011) (integrals of H2)
"""
from Qsun.Qapplication.Qoptimization.Qansatz import fermion_operator

def fermi_hubbard(sites, t=1.0, U=4.0, periodic=False, chemical_potential=0.0):
    """2*sites qubits: qubit 2i = site i spin up, qubit 2i + 1 = site i spin down"""
    terms, n = [], 2*sites
    for i in range(sites - 1 + int(periodic and sites > 2)):
        j = (i + 1) % sites
        for s in (0, 1):
            a, b = 2*i + s, 2*j + s
            terms += [(-t, ((a, True), (b, False))), (-t, ((b, True), (a, False)))]
    for i in range(sites):
        up, down = 2*i, 2*i + 1
        terms.append((U, ((up, True), (up, False), (down, True), (down, False))))
        terms += [(-chemical_potential, ((q, True), (q, False))) for q in (up, down)]
    return fermion_operator([x for x in terms if x[0] != 0], n)

def number_operator(qubit_num):
    return fermion_operator([(1.0, ((q, True), (q, False))) for q in range(qubit_num)], qubit_num)

def hydrogen_molecule():
    """4 spin orbitals: bonding up, bonding down, antibonding up, antibonding down (2 electrons)"""
    h = {0: -1.252477, 1: -0.475934}                          # one-electron integrals
    g = {(0, 0, 0, 0): 0.674493, (1, 1, 1, 1): 0.697397}      # two-electron integrals (pq|rs), chemist notation
    for key in ((0, 0, 1, 1), (1, 1, 0, 0)):
        g[key] = 0.663472
    for key in ((0, 1, 0, 1), (0, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 0)):
        g[key] = 0.181287
    terms = [(h[p], ((2*p + s, True), (2*p + s, False))) for p in (0, 1) for s in (0, 1)]
    for (p, q, r, s), value in g.items():                     # 1/2 sum (pq|rs) a_p^dag a_r^dag a_s a_q
        for x in (0, 1):
            for y in (0, 1):
                a, b, c, d = 2*p + x, 2*r + y, 2*s + y, 2*q + x
                if a != b and c != d:
                    terms.append((value/2, ((a, True), (b, True), (c, False), (d, False))))
    out = fermion_operator(terms, 4)
    nuclear = 0.529177/0.7414
    return [(c + (nuclear if p == 'IIII' else 0.0), p) for c, p in out]
