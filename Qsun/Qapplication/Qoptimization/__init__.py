# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qapplication.Qoptimization: quantum optimization algorithms built on Qsun
    Qhamiltonian        : Pauli Hamiltonians, expectation, exact ground state, TFIM / Heisenberg / Ising models
    Qoptimizers         : parameter-shift and finite-difference gradients, Adam, gradient descent, SPSA
    Qvqe                : VQE, hardware-efficient ansatz
    Qqubo               : QUBO tools (Max-Cut, number partitioning, Ising mapping),
                          Grover Adaptive Search, quantum annealing
    Qqaoa               : QAOA
    Qwalk_optimization  : Quantum Walk Optimization Algorithm (QWOA), continuous-time quantum walks
    Updated on Tuesday Dec 22, 2026
    Qansatz             : ansaetze with exact gradients (hardware-efficient, brickwork, Hamiltonian variational,
                          symmetry-preserving, UCCSD), operator pools, PauliCircuit
    Qadapt              : ADAPT-VQE and TETRIS-ADAPT-VQE
    Qmodels             : Fermi-Hubbard chain, hydrogen molecule (Jordan-Wigner)
    Qmixers             : QAOA mixers (XY, one-hot blocks, Grover, warm start, multi-angle, independent sets), Dicke states
    Qqaoa_variants      : ADAPT-QAOA, recursive QAOA
    Qpauli_encoding     : Max-Cut with many variables per qubit (Pauli correlation encoding)
    Qoptimizers         : also quantum natural gradient, Rotosolve, BFGS
"""
from Qsun.Qapplication.Qoptimization.Qhamiltonian import (expectation, hamiltonian_matrix, ground_state, diagonal,
                                                          transverse_field_ising, heisenberg, ising_hamiltonian)
from Qsun.Qapplication.Qoptimization.Qoptimizers import (parameter_shift_gradient, finite_difference_gradient, adam,
                                                         gradient_descent, spsa, natural_gradient, rotosolve, bfgs)
from Qsun.Qapplication.Qoptimization.Qvqe import VQE, hardware_efficient_ansatz, ansatz_num_params
from Qsun.Qapplication.Qoptimization.Qqubo import (qubo_cost, qubo_diagonal, brute_force, qubo_to_ising, maxcut_qubo,
                                                   cut_value, number_partitioning_qubo, grover_adaptive_search,
                                                   quantum_annealing)
from Qsun.Qapplication.Qoptimization.Qqaoa import QAOA
from Qsun.Qapplication.Qoptimization.Qansatz import (ANSATZE, PauliCircuit, PauliOperator, build_ansatz, brickwork,
                                                     hamiltonian_variational, hardware_efficient, operator_pool,
                                                     symmetry_preserving, uccsd)
from Qsun.Qapplication.Qoptimization.Qadapt import AdaptVQE
from Qsun.Qapplication.Qoptimization.Qmodels import fermi_hubbard, hydrogen_molecule, number_operator
from Qsun.Qapplication.Qoptimization.Qmixers import (MIXERS, GroverMixer, IndependentSetMixer, Mixer, WarmStartMixer,
                                                     XMixer, XYBlockMixer, XYMixer, build_mixer, dicke_state_circuit)
from Qsun.Qapplication.Qoptimization.Qqaoa_variants import AdaptQAOA, mixer_pool, recursive_qaoa
from Qsun.Qapplication.Qoptimization.Qpauli_encoding import PauliCorrelationMaxCut
from Qsun.Qapplication.Qoptimization.Qwalk_optimization import QWOA, ctqw_complete, ctqw_hypercube, ctqw_cycle
