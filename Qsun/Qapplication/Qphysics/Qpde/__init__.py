# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Partial differential equations
    Qtransitions    : finite-difference operators as transitions between bitstrings, circuits in the Bell basis
    Qwave_equations : AdvectionEquation, WaveEquation, MaxwellEquation (unitary: Hamiltonian simulation)
    Qschrodinger    : SchrodingerEquation in real space (split operator with the QFT), barrier_transmission
    Qlchs           : LCHS, linear combination of Hamiltonian simulations for dissipative linear equations
    Qdiffusion      : HeatEquation, AdvectionDiffusionEquation (LCHS)
    Qpoisson        : PoissonEquation (QFT, or QSVT)
    Qfluid          : BurgersEquation (Carleman, Cole-Hopf), LatticeBoltzmann
"""
from Qsun.Qapplication.Qphysics.Qpde.Qtransitions import TransitionHamiltonian, transition_rotation
from Qsun.Qapplication.Qphysics.Qpde.Qwave_equations import AdvectionEquation, MaxwellEquation, WaveEquation
from Qsun.Qapplication.Qphysics.Qpde.Qschrodinger import SchrodingerEquation, barrier_transmission
from Qsun.Qapplication.Qphysics.Qpde.Qlchs import LCHS, lchs_kernel, lchs_nodes
from Qsun.Qapplication.Qphysics.Qpde.Qdiffusion import AdvectionDiffusionEquation, HeatEquation
from Qsun.Qapplication.Qphysics.Qpde.Qpoisson import PoissonEquation
from Qsun.Qapplication.Qphysics.Qpde.Qfluid import BurgersEquation, LatticeBoltzmann
