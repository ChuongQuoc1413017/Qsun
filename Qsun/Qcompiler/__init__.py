# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Qsun.Qcompiler: from a quantum circuit to a cheaper circuit that is equivalent, or equal within a chosen error
    Qcompile       : compile_circuit (the driver: levels, objectives, gate sets, device, verification)
    Qgate_tools    : gate properties, inverse gates, cost of a circuit
    Qpeephole      : cancellation through commuting gates, fusion of one-qubit gates, simplifications for the input |0...0>
    Qphase_folding : merging of the Z rotations on the same parity (T count)
    Qdecompose     : KAK decomposition, multiplexed rotations, diagonal gates, quantum Shannon decomposition
    Qblocks        : resynthesis of the two-qubit blocks (exact or approximate)
    Qclifford      : Clifford tableaux and their resynthesis
    Qgridsynth     : Clifford+T approximation of RZ with about 3 log2(1/epsilon) T gates (Ross-Selinger)
    Qapproximate   : small gates, Clifford+T approximation of rotations, variational compilation of unitaries and states
    Qmapping       : SWAP insertion for a coupling graph (SABRE)
the tools that decide whether two circuits are equivalent are in Qsun.Qperformance.Qverify (circuit_equivalence)

    from Qsun.Qcompiler import compile_circuit
    result = compile_circuit(circuit)              # a Qsun circuit or a lazy Qsun.Qsimulator.Circuit
    print(result.summary())
    result.circuit                                 # the new circuit
"""
from Qsun.Qcompiler.Qgate_tools import circuit_metrics, inverse_entry, one_qubit_gates
from Qsun.Qcompiler.Qpeephole import cancel_gates, fuse_one_qubit, simplify_zero_input
from Qsun.Qcompiler.Qphase_folding import fold_phases
from Qsun.Qcompiler.Qdecompose import (controlled_gate, decompose, diagonal_circuit, interaction, kak,
                                       multi_controlled_x, multiplexed_rotation, two_qubit_circuit, two_qubit_cnots,
                                       unitary_circuit)
from Qsun.Qcompiler.Qblocks import collect_blocks, resynthesize_blocks
from Qsun.Qcompiler.Qclifford import clifford_circuit, clifford_tableau, resynthesize_clifford
from Qsun.Qcompiler.Qapproximate import (approximate_one_qubit, clifford_t, compile_state, compile_unitary,
                                         distance_to_identity, drop_small_gates)
from Qsun.Qcompiler.Qgridsynth import approximate_rz, exact_synthesis
from Qsun.Qcompiler.Qmapping import coupling_edges, route_circuit, undo_layout
from Qsun.Qcompiler.Qcompile import BASES, OBJECTIVES, CompilationResult, absorb_swap_gates, compile_circuit
