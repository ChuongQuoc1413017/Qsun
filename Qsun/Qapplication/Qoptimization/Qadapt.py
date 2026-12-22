# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

ADAPT-VQE: the ansatz grows one operator at a time
    1. for every generator G of a pool, the derivative of the energy when exp(-i theta G) is added at theta = 0 is
       -i <psi|[H, G]|psi> = 2 Im <H psi|G psi>
    2. add the generator with the largest derivative (TETRIS: also the next ones that act on other qubits, so the circuit
       is shallower), 3. optimize all the parameters from their last values (BFGS, exact gradients), 4. repeat until the
       largest derivative is below a threshold
    a zero derivative for the whole pool is not a proof of convergence: the pool can be too small, or the state can be
    stationary (gradient trough); `converged_` only says that the derivatives are small

References: H. R. Grimsley et al., Nat. Commun. 10, 3007 (2019); H. L. Tang et al., PRX Quantum 2, 020310 (2021) (qubit pool);
            P. G. Anastasiou et al., Phys. Rev. Research 6, 013254 (2024) (TETRIS); J. Stadelmann et al., arXiv:2512.25004
            (2025) (gradient troughs)
"""
import numpy as np
from Qsun.Qapplication.Qoptimization.Qansatz import PauliCircuit, PauliOperator, operator_pool
from Qsun.Qapplication.Qoptimization.Qoptimizers import bfgs

class AdaptVQE:
    def __init__(self, hamiltonian, pool='local', reference=None, n_electrons=None, tetris=False, threshold=1e-3,
                 max_operators=30, iterations=200):
        """pool: name (Qansatz.operator_pool) or list of generators; reference: initial bitstring (default: the
        determinant |1...10...0> with n_electrons, or 0...0)"""
        self.hamiltonian = hamiltonian
        self.qubit_num = n = len(hamiltonian[0][1])
        self.pool = operator_pool(pool, n, hamiltonian, n_electrons) if isinstance(pool, str) else pool
        if reference is None and n_electrons is not None:
            reference = '1'*n_electrons + '0'*(n - n_electrons)
        self.reference, self.tetris = reference, tetris
        self.threshold, self.max_operators, self.iterations = threshold, max_operators, iterations

    def run(self):
        """results: energy_, theta_, ansatz_ (PauliCircuit), operators_ (indices in the pool), history_ (energies),
        gradients_ (largest derivative before every step), converged_"""
        H = PauliOperator(self.hamiltonian)
        generators = [PauliOperator(g) for g in self.pool]
        support = [{q for _, p in g for q, c in enumerate(p) if c != 'I'} for g in self.pool]
        ansatz, theta = PauliCircuit(self.qubit_num, self.reference), np.zeros(0)
        psi = ansatz.state(theta)
        self.history_ = [float(np.real(np.vdot(psi, H.apply(psi))))]
        self.operators_, self.gradients_, self.converged_ = [], [], False
        while len(self.operators_) < self.max_operators:
            Hpsi = H.apply(psi)
            derivative = np.array([2*np.imag(np.vdot(Hpsi, g.apply(psi))) for g in generators])
            self.gradients_.append(float(np.abs(derivative).max()))
            if self.gradients_[-1] < self.threshold:
                self.converged_ = True
                break
            ansatz, used = ansatz.extended(), set()
            for k in np.argsort(-np.abs(derivative), kind='stable'):
                if used & support[k] or abs(derivative[k]) < self.threshold or len(self.operators_) >= self.max_operators:
                    continue
                parameter = ansatz.new_parameter()
                for c, p in self.pool[k]:
                    ansatz.rotation(p, parameter, 2*c)
                self.operators_.append(int(k))
                used |= support[k]
                if not self.tetris:
                    break
            start = np.concatenate([theta, np.zeros(ansatz.n_params - len(theta))])
            theta, history = bfgs(lambda t: ansatz.value_and_gradient(t, H), start, self.iterations)
            psi = ansatz.state(theta)
            self.history_.append(history[-1])
        self.ansatz_, self.theta_, self.energy_ = ansatz, theta, self.history_[-1]
        self.state_ = ansatz.circuit(theta)
        return self
