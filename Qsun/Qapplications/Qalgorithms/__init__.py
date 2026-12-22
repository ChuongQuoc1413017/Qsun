# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qapplications.Qalgorithms: well-known quantum algorithms built on Qsun
    Qfourier           : QFT, IQFT
    Qphase_estimation  : QPE, estimate_phase
    Qgrover            : grover, grover_search, phase_oracle, diffusion
    Qoracles           : deutsch_jozsa, bernstein_vazirani, function_oracle
    Qshor              : shor, order_finding, order_finding_circuit, modular_multiplication
    Qmonte_carlo       : amplitude_estimation, monte_carlo_expectation (Quantum Monte Carlo)
    Qhhl               : hhl, hhl_circuit (linear systems, Harrow-Hassidim-Lloyd)          [Dec 05, 2026]
    Qsignal_processing : qsp_phases, qsp_polynomial, qsp_circuit (Quantum Signal Processing) [Dec 05, 2026]
    Qsvt               : block_encoding, qsvt_transform, qsvt_circuit, qsvt_linear_solver
                         (Quantum Singular Value Transformation)                           [Dec 05, 2026]
"""
from Qsun.Qapplications.Qalgorithms.Qfourier import QFT, IQFT
from Qsun.Qapplications.Qalgorithms.Qphase_estimation import QPE, estimate_phase
from Qsun.Qapplications.Qalgorithms.Qgrover import grover, grover_search, phase_oracle, diffusion, optimal_iterations
from Qsun.Qapplications.Qalgorithms.Qoracles import deutsch_jozsa, bernstein_vazirani, function_oracle
from Qsun.Qapplications.Qalgorithms.Qshor import shor, order_finding, order_finding_circuit, modular_multiplication
from Qsun.Qapplications.Qalgorithms.Qmonte_carlo import (amplitude_estimation, monte_carlo_expectation,
                                                         monte_carlo_state, state_preparation_matrix, grover_operator)
from Qsun.Qapplications.Qalgorithms.Qhhl import hhl, hhl_circuit
from Qsun.Qapplications.Qalgorithms.Qsignal_processing import (qsp_phases, qsp_polynomial, qsp_unitary, qsp_circuit,
                                                               signal_operator, chebyshev_coefficients, w_to_reflection)
from Qsun.Qapplications.Qalgorithms.Qsvt import (block_encoding, qsvt_sequence, qsvt_circuit, qsvt_transform,
                                                 inverse_polynomial, qsvt_linear_solver)
