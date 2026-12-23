# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

simulate(circuit, method='auto'): run a circuit with the cheapest suitable simulator
    'auto' asks Qsun.Qperformance.Qanalysis.simulation_cost for the cost of every simulator (from the gate log only) and runs
    the cheapest exact one that fits in max_memory; any method can also be forced:
        any output : 'state_vector', 'stabilizer', 'clifford_t', 'mps', 'sparse', 'decision_diagram', 'reversible'
        some outputs (chosen by 'auto' only when `task` says what is needed):
                     'tensor_network' (amplitude, expectation), 'feynman' (amplitude),
                     'schrodinger_feynman' (amplitude, sample, expectation), 'matchgate' (probability, sample,
                     expectation), 'pauli_propagation' (expectation)
        Monte Carlo or approximate, never chosen by 'auto':
                     'quasi_probability' (expectation, probability, with a standard error), 'neural_network'
        noisy      : 'density_matrix', 'low_rank', 'pauli_frame', 'trajectories', 'pauli_propagation',
                     'quasi_probability'
    every result has the same interface:
        amplitude(bits), probability(bits), sample(shots, seed) -> (bitstrings, counts),
        expectation('XZIY'), statevector() (small n), plus .chosen_method and .cost (the estimates used)
    (an output that a method does not have falls back to the state vector up to 20 qubits, and raises an error above)

Updated on Tuesday Dec 22, 2026: tensor-network, decision-diagram, Feynman, Schroedinger-Feynman, Pauli-propagation,
    matchgate, reversible and noisy simulators; task=, noise=, optimize= and method options
"""
from Qsun.Qsimulator.Qcircuit import Circuit
from Qsun.Qsimulator.Qgates_log import expand_diffusion
from Qsun.Qsimulator.Qstatevector import StateVectorSimulator
from Qsun.Qsimulator.Qstabilizer import CliffordTSimulator, is_clifford_entry
from Qsun.Qsimulator.Qmps import MPSSimulator
from Qsun.Qsimulator.Qsparse import SparseSimulator
from Qsun.Qsimulator.Qtensor import TensorNetworkSimulator
from Qsun.Qsimulator.Qdecision import DecisionDiagramSimulator
from Qsun.Qsimulator.Qfeynman import FeynmanSimulator, SchrodingerFeynmanSimulator
from Qsun.Qsimulator.Qpropagation import PauliPropagationSimulator
from Qsun.Qsimulator.Qmatchgate import MatchgateSimulator
from Qsun.Qsimulator.Qquasi import QuasiProbabilitySimulator
from Qsun.Qsimulator.Qneural import NeuralNetworkSimulator
from Qsun.Qsimulator.Qreversible import ReversibleSimulator
from Qsun.Qsimulator.Qnoisy import (DensityMatrixSimulator, LowRankSimulator, PauliFrameSimulator, TrajectorySimulator,
                                    is_pauli_noise)
from Qsun.Qsimulator.Qcost import TASKS

METHODS = ('state_vector', 'stabilizer', 'clifford_t', 'mps', 'sparse', 'decision_diagram', 'reversible',
           'tensor_network', 'feynman', 'schrodinger_feynman', 'matchgate', 'pauli_propagation',
           'quasi_probability', 'neural_network')
NOISY_METHODS = ('density_matrix', 'low_rank', 'pauli_frame', 'trajectories', 'pauli_propagation', 'quasi_probability')

_CLASSES = {'tensor_network': TensorNetworkSimulator, 'decision_diagram': DecisionDiagramSimulator,
            'feynman': FeynmanSimulator, 'schrodinger_feynman': SchrodingerFeynmanSimulator,
            'pauli_propagation': PauliPropagationSimulator, 'matchgate': MatchgateSimulator,
            'quasi_probability': QuasiProbabilitySimulator, 'neural_network': NeuralNetworkSimulator,
            'reversible': ReversibleSimulator, 'density_matrix': DensityMatrixSimulator, 'low_rank': LowRankSimulator,
            'pauli_frame': PauliFrameSimulator, 'trajectories': TrajectorySimulator}

def choose_method(circuit, max_memory=8*2**30, max_bond=256, max_terms=2**20, exact=True, task=None):
    """(method, cost dict) chosen by Qanalysis.simulation_cost"""
    from Qsun.Qperformance.Qanalysis.Qcomplexity import simulation_cost
    cost = simulation_cost(circuit, max_memory=max_memory, max_bond=max_bond, max_terms=max_terms, task=task)
    return (cost['cheapest_method'] if exact else cost['cheapest_any_method']), cost

def choose_noisy_method(circuit, noise, task=None, max_memory=8*2**30):
    """method for a noisy circuit: exact density matrix when it is small, Pauli frames for Clifford circuits with Pauli
    noise, Pauli propagation for expectation values of other large circuits, quantum trajectories otherwise"""
    n = circuit.qubit_num
    if n <= 8:
        return 'density_matrix'
    if task in (None, 'sample', 'expectation') and is_pauli_noise(noise) and all(is_clifford_entry(e) for e in circuit.visual):
        return 'pauli_propagation' if task == 'expectation' else 'pauli_frame'       # exact and cheap for Clifford gates
    if n <= 13 and 16*4**n <= max_memory/3:
        return 'density_matrix'
    if task in (None, 'expectation') and 16*2**n > max_memory:       # only expectation values are possible
        return 'pauli_propagation'
    return 'trajectories'

def make_simulator(method, n, max_bond=256, cutoff=1e-12, max_terms=2**20, **options):
    """a simulator in |0...0>; options go to its constructor (e.g. noise=, threshold=, max_size=, cut=, max_rank=)"""
    if method == 'state_vector':
        return StateVectorSimulator(n, **options)
    if method == 'stabilizer':
        return CliffordTSimulator(n, clifford_only=True, **options)
    if method == 'clifford_t':
        return CliffordTSimulator(n, max_terms=max_terms, **options)
    if method == 'mps':
        return MPSSimulator(n, max_bond=max_bond, cutoff=cutoff, **options)
    if method == 'sparse':
        return SparseSimulator(n, max_terms=max_terms, **options)
    if method in _CLASSES:
        return _CLASSES[method](n, **options)
    raise ValueError(f"method must be 'auto' or one of {METHODS + NOISY_METHODS[:-2]}")

def _run_or_raise(circuit, n, max_bond, cutoff, max_terms, cost, options, tolerance=1e-8):
    """sparse simulator or MPS for a circuit without any method that is exact for sure; MemoryError when both fail"""
    simulator, method = None, 'sparse'
    if n <= 62 and not options:
        try:
            simulator = make_simulator('sparse', n, max_terms=max_terms).run(circuit.visual)
        except MemoryError:
            simulator = None
    if simulator is None:
        method = 'mps'
        simulator = make_simulator('mps', n, max_bond, cutoff, **options)
        simulator.run(circuit.visual)
        if simulator.truncation_error > tolerance:
            raise MemoryError(f"no exact method fits: a matrix product state with max_bond = {max_bond} loses a weight of "
                              f"{simulator.truncation_error:.2g}. Increase max_memory, max_terms or max_bond, or accept the "
                              "approximation with exact=False")
    simulator.cost, simulator.chosen_method = cost, method
    return simulator

def simulate(circuit, method='auto', max_memory=8*2**30, max_bond=256, cutoff=1e-12, max_terms=2**20, exact=True,
             task=None, noise=None, optimize=False, **options):
    """run the gate log of a circuit (a lazy Qsimulator.Circuit, or any Qsun circuit, assumed to start in |0...0>)
    method='auto': the cheapest method according to Qanalysis.simulation_cost (exact=False also allows a truncated
    MPS); returns the simulator, with .chosen_method and .cost
    task    : None (any output) or what is needed: 'amplitude', 'probability', 'sample', 'expectation'
              (more methods can then be chosen, e.g. tensor networks for one amplitude of a shallow circuit)
    noise   : a Qsun.Qnoise.NoiseModel, its errors act after every gate (default: circuit.noise, the model of a circuit made
              with Qubit(n, noise=model); Circuit.from_wavefunction(circuit) keeps only the gates, without the noise)
    optimize: first replace the circuit by one with fewer gates and the same output state (Qsun.Qcompiler, up to a
              global phase; the native gates are kept)
    options : arguments of the simulator class, e.g. threshold=1e-6 for 'pauli_propagation'"""
    if task is not None and task not in ('amplitude', 'probability', 'sample', 'expectation'):
        raise ValueError("task must be None, 'amplitude', 'probability', 'sample' or 'expectation'")
    from Qsun.Qmeas import warn_collapsed
    warn_collapsed(circuit, 'simulate')
    n = circuit.qubit_num
    # Updated on Tuesday Dec 22, 2026: the noise model of the circuit was ignored
    noise = getattr(circuit, 'noise', None) if noise is None else noise
    if noise is not None:
        if optimize:
            raise ValueError("optimize=True changes the gates, so the noise would act on another circuit: compile it first")
        if method == 'auto':
            method = choose_noisy_method(circuit, noise, task, max_memory)
        elif method not in NOISY_METHODS:
            raise ValueError(f"a noisy circuit needs method='auto' or one of {NOISY_METHODS}")
        options['noise'] = noise
    elif optimize:
        from Qsun.Qcompiler import compile_circuit
        circuit = compile_circuit(circuit, level=1, objective='t_count', zero_input=True, verify=False).circuit
    if noise is None:                              # Updated on Tuesday Dec 22, 2026: Grover circuits
        circuit = Circuit.from_log(n, expand_diffusion(circuit.visual))
    cost = None
    if method == 'auto':
        method, cost = choose_method(circuit, max_memory, max_bond, max_terms, exact, task)
        # Updated on Wednesday Dec 23, 2026: when no method is certainly exact, the bounds may be pessimistic: try the sparse
        # simulator, then the MPS, and check that nothing was truncated (before, a truncated MPS was returned)
        if exact and noise is None and method == 'mps' and not cost['methods']['mps'].get('exact', True):
            return _run_or_raise(circuit, n, max_bond, cutoff, max_terms, cost, options)
    simulator = make_simulator(method, n, max_bond, cutoff, max_terms, **options)
    simulator.run(circuit.visual)
    simulator.cost = cost
    simulator.chosen_method = method
    return simulator
