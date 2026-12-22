# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 08, 2026

Qsun.Qperformance.Qverify: verification and benchmarking of quantum states, circuits, channels and algorithms
    Qresult           : VerificationResult (verdict, estimate, confidence interval, samples, reproducibility data)
    Qstate_verify     : fidelity, trace distance, purity, reduced states, exact state / stabilizer verification,
                        GHZ entanglement witness, local marginals (local-to-global verification)
    Qcircuit_verify   : circuit unitaries, equivalence checking (unitary / basis / random inputs), process and
                        average gate fidelity, Hoare triples, runtime assertions
    Qequivalence      : equivalence of larger circuits: Clifford tableaux, path sums, decision diagrams, rewriting of the
                        miter, automatic choice; operator and diamond norm distance of two unitaries
    Qstatistics       : finite-shot Pauli measurements, Hoeffding / Wilson bounds, direct fidelity estimation,
                        stabilizer testing, classical shadows, fidelity hypothesis tests, distribution tests,
                        sample complexity
    Qchannel_verify   : Choi and chi matrices, process / average gate fidelity, diamond distance (exact or bounds),
                        Choi matrix of a noisy Qsun circuit, channel verification
    Qalgorithm_verify : QFT, Grover, phase estimation, teleportation and VQE against their specifications,
                        linear cross-entropy benchmarking
    Qbenchmark        : benchmark of verification methods (accuracy, cost, false acceptance / rejection),
                        cross-check with Qiskit through OpenQASM, result tables
"""
from Qsun.Qperformance.Qverify.Qresult import VerificationResult
from Qsun.Qperformance.Qverify.Qstate_verify import (as_density, as_vector, fidelity, trace_distance, purity,
                                                     reduced_state, verify_state, verify_reduced, verify_stabilizers,
                                                     pauli_expectation, ghz_witness, local_marginals, local_distance)
from Qsun.Qperformance.Qverify.Qcircuit_verify import (circuit_unitary, replay, unitary_distance, process_fidelity,
                                                       average_gate_fidelity, random_state, circuit_equivalence,
                                                       hoare_triple, assert_state)
from Qsun.Qperformance.Qverify.Qequivalence import (PathSum, equivalence_auto, equivalence_decision_diagram,
                                                    equivalence_path_sum, equivalence_rewriting, equivalence_stabilizer,
                                                    unitary_error)
from Qsun.Qperformance.Qverify.Qstatistics import (measure_pauli, rotated_probabilities, hoeffding_samples,
                                                   hoeffding_interval, wilson_interval, samples_to_distinguish,
                                                   pauli_product, stabilizer_group_element, direct_fidelity_estimation,
                                                   stabilizer_test, stabilizer_test_samples, classical_shadow,
                                                   shadow_expectation, shadow_fidelity, fidelity_test,
                                                   distribution_test)
from Qsun.Qperformance.Qverify.Qchannel_verify import (kraus_operators, choi_matrix, chi_matrix, diamond_distance,
                                                       circuit_choi, verify_channel)
from Qsun.Qperformance.Qverify.Qchannel_verify import process_fidelity as channel_process_fidelity
from Qsun.Qperformance.Qverify.Qchannel_verify import average_gate_fidelity as channel_average_gate_fidelity
from Qsun.Qperformance.Qverify.Qalgorithm_verify import (verify_qft, verify_grover, verify_phase_estimation,
                                                         verify_teleportation, verify_vqe, linear_xeb)
from Qsun.Qperformance.Qverify.Qbenchmark import depolarized_state, benchmark_methods, cross_check, report
