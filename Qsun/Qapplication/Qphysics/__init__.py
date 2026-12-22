# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Qsun.Qapplication.Qphysics: applications of quantum algorithms in physics (one sub-package per field)
    Qpde           : partial differential equations: wave, advection and Maxwell equations (Hamiltonian simulation in the Bell
                     basis), Schroedinger equation, heat and advection-diffusion (LCHS), Poisson equation, Burgers equation
                     (Carleman linearization, Cole-Hopf), lattice Boltzmann method
    Qmany_body     : real-time dynamics, out-of-time-order correlators, dynamical structure factors, Krylov and sample-based
                     Krylov diagonalization
    Qopen_systems  : Lindblad equation, thermal and ground states with one bath qubit
    Qhigh_energy   : Schwinger model (string breaking), Z2 gauge theory, collective neutrino oscillations
    shared module  : Qproduct_formulas (Trotter-Suzuki and multi-product formulas, exact evolution)
"""
from Qsun.Qapplication.Qphysics import Qpde, Qmany_body, Qopen_systems, Qhigh_energy
from Qsun.Qapplication.Qphysics.Qproduct_formulas import product_formula, multi_product_weights, evolve_exact, expm
