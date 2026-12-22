# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Variational Quantum Eigensolver (VQE)
    E(theta) = <psi(theta)|H|psi(theta)> >= E_0, minimized with a classical optimizer
    ansatz: hardware-efficient layers of RY (and RZ) rotations + CNOT entanglers
    Updated on Tuesday Dec 22, 2026: other ansaetze (Qansatz: 'brickwork', 'hamiltonian_variational', 'symmetry_preserving',
    'uccsd', or any PauliCircuit), exact adjoint gradients for them, and the optimizers 'bfgs', 'natural' and 'rotosolve'

Reference: A. Peruzzo et al., Nat. Commun. 5, 4213 (2014); A. Kandala et al., Nature 549, 242 (2017)
"""
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import RY, RZ, CNOT
from Qsun.Qapplication.Qoptimization.Qhamiltonian import expectation, num_qubits
from Qsun.Qapplication.Qoptimization.Qoptimizers import (parameter_shift_gradient, adam, spsa, bfgs, natural_gradient,
                                                         rotosolve)
from Qsun.Qapplication.Qoptimization.Qansatz import PauliCircuit, PauliOperator, build_ansatz, hardware_efficient

def ansatz_num_params(qubit_num, n_layers, rotation='RY'):
    if rotation not in ('RY', 'RYRZ'):
        raise ValueError("rotation must be 'RY' or 'RYRZ'")
    return qubit_num*(n_layers + 1)*len(rotation)//2

def hardware_efficient_ansatz(theta, qubit_num, n_layers, rotation='RY', entanglement='linear'):
    """rotation layer, then n_layers x (CNOT entangler + rotation layer)
    rotation: 'RY' (real amplitudes) or 'RYRZ'; entanglement: 'linear', 'circular' or 'full'"""
    if rotation not in ('RY', 'RYRZ'):
        raise ValueError("rotation must be 'RY' or 'RYRZ'")
    if entanglement not in ('linear', 'circular', 'full'):
        raise ValueError("entanglement must be 'linear', 'circular' or 'full'")
    circuit = Qubit(qubit_num)
    k = 0
    for layer in range(n_layers + 1):
        if layer > 0:
            if entanglement == 'full':
                pairs = [(i, j) for i in range(qubit_num) for j in range(i+1, qubit_num)]
            else:
                pairs = [(i, i+1) for i in range(qubit_num - 1)]
                if entanglement == 'circular' and qubit_num > 2:
                    pairs.append((qubit_num - 1, 0))
            for i, j in pairs:
                CNOT(circuit, i, j)
        for q in range(qubit_num):
            RY(circuit, q, theta[k])
            k += 1
            if rotation == 'RYRZ':
                RZ(circuit, q, theta[k])
                k += 1
    return circuit

class VQE:
    def __init__(self, hamiltonian, n_layers=2, rotation='RY', entanglement='linear',
                 optimizer='adam', lr=0.05, iterations=200, seed=None, ansatz=None, **ansatz_options):
        """
        Parameters:
        -----------
        hamiltonian : list of (coefficient, pauli string)
        n_layers : int, number of entangling layers of the hardware-efficient ansatz
        rotation : 'RY' or 'RYRZ'
        entanglement : 'linear', 'circular' or 'full'
        optimizer : 'adam' (parameter-shift gradient) or 'spsa'; also 'bfgs', 'natural' (quantum natural gradient,
                    momentum=... in ansatz_options) and 'rotosolve' (one rotation per parameter)
        ansatz : None (hardware-efficient, with the arguments above), a name of Qansatz.ANSATZE (n_layers and
                 ansatz_options are its arguments, e.g. n_electrons=2 for 'uccsd'), or a Qansatz.PauliCircuit
        """
        if optimizer not in ('adam', 'spsa', 'bfgs', 'natural', 'rotosolve'):
            raise ValueError("optimizer must be 'adam', 'spsa', 'bfgs', 'natural' or 'rotosolve'")
        self.momentum = ansatz_options.pop('momentum', 0.0)
        self.hamiltonian = hamiltonian
        self.qubit_num = num_qubits(hamiltonian)
        self.n_layers = n_layers
        self.rotation = rotation
        self.entanglement = entanglement
        self.optimizer = optimizer
        self.lr = lr
        self.iterations = iterations
        self.rng = np.random.default_rng(seed)
        self.n_params = ansatz_num_params(self.qubit_num, n_layers, rotation)
        self.ansatz = None                          # None: the original circuit and parameter-shift gradient
        if isinstance(ansatz, PauliCircuit):
            if ansatz_options:
                raise TypeError(f"unknown options {sorted(ansatz_options)}")
            if ansatz.qubit_num != self.qubit_num:
                raise ValueError("the ansatz and the Hamiltonian have different numbers of qubits")
            self.ansatz = ansatz
        elif ansatz is not None:
            if ansatz == 'hardware_efficient':
                ansatz_options = dict(rotation=rotation, entanglement=entanglement, **ansatz_options)
            self.ansatz = build_ansatz(ansatz, hamiltonian, n_layers=n_layers, **ansatz_options)
        elif ansatz_options:
            raise TypeError(f"unknown options {sorted(ansatz_options)}")
        elif optimizer in ('bfgs', 'natural'):
            self.ansatz = hardware_efficient(self.qubit_num, n_layers, rotation, entanglement)
        if self.ansatz is not None:
            self.n_params = self.ansatz.n_params
            self._operator = PauliOperator(hamiltonian)

    def circuit(self, theta):
        if self.ansatz is not None:
            return self.ansatz.circuit(theta)
        return hardware_efficient_ansatz(theta, self.qubit_num, self.n_layers, self.rotation, self.entanglement)

    def energy(self, theta):
        if self.ansatz is not None:
            psi = self.ansatz.state(theta)
            return float(np.real(np.vdot(psi, self._operator.apply(psi))))
        return expectation(self.circuit(theta), self.hamiltonian)

    def _gradient(self, cost, theta):
        if self.ansatz is not None:
            return self.ansatz.value_and_gradient(theta, self._operator)[1]
        return parameter_shift_gradient(cost, theta)

    def run(self, theta=None):
        """minimize the energy, return self (results in self.energy_, self.theta_, self.history_)"""
        if theta is None:
            theta = self.rng.uniform(-0.1, 0.1, self.n_params)
        if self.optimizer == 'spsa':
            self.theta_, self.history_ = spsa(self.energy, theta, iterations=self.iterations,
                                              seed=int(self.rng.integers(1 << 31)))
        elif self.optimizer == 'rotosolve':
            if self.ansatz is not None:
                used = [op[2] for op in self.ansatz.ops if op[0] == 'rotation']
                if len(set(used)) != len(used) or any(op[0] == 'rotation' and abs(op[3]) != 1 for op in self.ansatz.ops):
                    raise ValueError("Rotosolve needs one rotation per parameter")
            self.theta_, self.history_ = rotosolve(self.energy, theta, iterations=self.iterations)
        elif self.optimizer == 'bfgs':
            self.theta_, self.history_ = bfgs(lambda t: self.ansatz.value_and_gradient(t, self._operator), theta,
                                              self.iterations)
        elif self.optimizer == 'natural':
            self.theta_, self.history_ = natural_gradient(self.energy, theta, self._gradient, self.ansatz.metric, self.lr,
                                                          self.iterations, self.momentum)
        else:
            self.theta_, self.history_ = adam(self.energy, theta, self._gradient,
                                              lr=self.lr, iterations=self.iterations)
        self.energy_ = self.energy(self.theta_)
        self.state_ = self.circuit(self.theta_)
        return self
