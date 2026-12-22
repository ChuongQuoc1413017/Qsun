# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Many-body physics, H = [(coefficient, 'pauli string'), ...]
(models: transverse_field_ising, heisenberg and fermi_hubbard of Qsun.Qapplication.Qoptimization)
    Qdynamics     : trotter_circuit, time_evolution, observables_in_time, multi_product_expectation
    Qscrambling   : otoc, otoc_circuit, scrambling_map (out-of-time-order correlators)
    Qspectroscopy : time_correlation, correlation_circuit, structure_factor
    Qkrylov       : krylov_diagonalization (KQD), sample_krylov (SKQD), subspace_ground_state
"""
from Qsun.Qapplication.Qphysics.Qmany_body.Qdynamics import (basis_state, expectation_values, multi_product_expectation,
                                                             observables_in_time, pauli_evolution, time_evolution,
                                                             trotter_circuit)
from Qsun.Qapplication.Qphysics.Qmany_body.Qscrambling import otoc, otoc_circuit, scrambling_map
from Qsun.Qapplication.Qphysics.Qmany_body.Qspectroscopy import correlation_circuit, structure_factor, time_correlation
from Qsun.Qapplication.Qphysics.Qmany_body.Qkrylov import (krylov_diagonalization, krylov_states, sample_krylov,
                                                           subspace_ground_state)
