# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Qsun.Qsimulator: classical simulators beyond the state vector, and an automatic choice between them
    Qcircuit     : Circuit, a lazy circuit (gate log only, any number of qubits); the usual Qsun gates record on it
    Qstabilizer  : StabilizerState, CliffordTSimulator (clifford_only=True: Gottesman-Knill stabilizer simulator;
                   otherwise Clifford+T / Clifford + small non-Clifford gates as a sum of Paulis on a stabilizer state)
    Qmps         : MPSSimulator, matrix product states for low-entanglement circuits (truncation by max_bond, cutoff)
    Qsparse      : SparseSimulator, only the non-zero amplitudes (reversible arithmetic, oracles, few superpositions)
    Qstatevector : StateVectorSimulator, the Qsun core behind the same interface
    Qtensor      : TensorNetworkSimulator, contraction of the circuit's tensor network (amplitudes, batches of amplitudes,
                   light-cone expectations; greedy orders, slicing)
    Qdecision    : DecisionDiagramSimulator, repeated sub-vectors stored once (QuIDD / QMDD); DecisionDiagram
    Qfeynman     : FeynmanSimulator (sum over paths, almost no memory), SchrodingerFeynmanSimulator (two halves of the
                   qubits, one simulation per Schmidt term of the gates across the cut)
    Qpropagation : PauliPropagationSimulator, expectation values in the Heisenberg picture (also noisy, truncation bound)
    Qquasi       : QuasiProbabilitySimulator, Monte Carlo over Pauli paths (any gate, any noise, cost = negativity)
    Qneural      : NeuralNetworkSimulator, restricted Boltzmann machine trained gate by gate (approximate)
    Qmatchgate   : MatchgateSimulator, free-fermion circuits (nearest-neighbour matchgates) in polynomial time
    Qreversible  : ReversibleSimulator, classical reversible logic (Toffoli circuits), millions of qubits, truth tables
    Qnoisy       : noisy circuits: DensityMatrixSimulator, LowRankSimulator, PauliFrameSimulator, TrajectorySimulator
    Qcost        : estimate_costs, cost of every simulator from the gate log (used by Qanalysis.simulation_cost)
    Qauto        : simulate(circuit, method='auto'), choose_method
    Qbase        : Simulator (common interface), gate-by-gate sampling from amplitudes
    Qpauli       : Pauli algebra (symplectic rows, Clifford tables, Pauli decompositions)
"""
from Qsun.Qsimulator.Qcircuit import Circuit
from Qsun.Qsimulator.Qstabilizer import StabilizerState, CliffordTSimulator, is_clifford_entry
from Qsun.Qsimulator.Qmps import MPSSimulator
from Qsun.Qsimulator.Qsparse import SparseSimulator
from Qsun.Qsimulator.Qstatevector import StateVectorSimulator
from Qsun.Qsimulator.Qtensor import TensorNetworkSimulator, plan_contraction, contract_network
from Qsun.Qsimulator.Qdecision import DecisionDiagramSimulator, DecisionDiagram
from Qsun.Qsimulator.Qfeynman import FeynmanSimulator, SchrodingerFeynmanSimulator
from Qsun.Qsimulator.Qpropagation import PauliPropagationSimulator
from Qsun.Qsimulator.Qquasi import QuasiProbabilitySimulator
from Qsun.Qsimulator.Qneural import NeuralNetworkSimulator
from Qsun.Qsimulator.Qmatchgate import MatchgateSimulator
from Qsun.Qsimulator.Qreversible import ReversibleSimulator
from Qsun.Qsimulator.Qnoisy import (DensityMatrixSimulator, LowRankSimulator, PauliFrameSimulator,
                                    TrajectorySimulator)
from Qsun.Qsimulator.Qcost import estimate_costs, TASKS
from Qsun.Qsimulator.Qauto import (simulate, choose_method, choose_noisy_method, make_simulator, METHODS,
                                   NOISY_METHODS)
