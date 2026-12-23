# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Library of ansaetze for variational algorithms, with exact gradients in one backward pass
    PauliCircuit: a sequence of Pauli rotations exp(-i (c_1 theta_k1 + ...) P/2) and fixed gates (H, X, S, CNOT, CZ, ...);
        a parameter may enter several rotations, with different coefficients
        circuit(theta)  : the same circuit made of Qsun gates (RX, RY, RZ, and basis changes + CNOT ladder + RZ)
        value_and_gradient : <H> and all its derivatives by adjoint differentiation: about 3 circuit runs in total, against
                             2 runs per rotation for the parameter-shift rule
    Ansaetze
        hardware_efficient    : layers of RY (RZ) rotations and CNOT (same circuit as Qvqe.hardware_efficient_ansatz)
        brickwork             : alternating layers of two-qubit blocks (shallow: no barren plateau for local costs)
        hamiltonian_variational (HVA): exp(-i theta H_g) for every group g of commuting terms of the Hamiltonian
        symmetry_preserving   : hopping gates that keep the number of 1s (particles), from a reference bitstring
        uccsd                 : unitary coupled cluster, single and double excitations (Jordan-Wigner, one Trotter step)
        build_ansatz          : by name
    Adaptive ansatz: operator_pool ('local', 'qubit', 'qubit_excitation', 'fermionic', 'hamiltonian'), used by Qadapt.AdaptVQE

References: T. Jones and J. Gacon, arXiv:2009.02823 (2020) (adjoint gradients);
            M. Cerezo et al., Nat. Commun. 12, 1791 (2021) (alternating layers, barren plateaus);
            D. Wecker, M. B. Hastings, M. Troyer, Phys. Rev. A 92, 042303 (2015); R. Wiersema et al., PRX Quantum 1, 020319
            (2020) (HVA); B. T. Gard et al., npj Quantum Inf. 6, 10 (2020) (symmetry-preserving circuits);
            J. Romero et al., Quantum Sci. Technol. 4, 014008 (2019) (unitary coupled cluster)
"""
from itertools import combinations
import numpy as np
from Qsun.Qcircuit import Qubit
from Qsun.Qgates import CNOT, CPhase, H, RX, RY, RZ, S, X, Phase

_FIXED = {'H': np.array([[1, 1], [1, -1]])/np.sqrt(2), 'X': np.array([[0, 1], [1, 0]]), 'S': np.diag([1, 1j]),
          'SDG': np.diag([1, -1j])}

def pauli_action(pauli):
    """(target index, phase) with P|x> = phase[x] |target[x]>; pauli: string, qubit 0 first"""
    n = len(pauli)
    index = np.arange(2**n)
    flip = sum(1 << (n - 1 - q) for q, c in enumerate(pauli) if c in 'XY')
    phase = np.ones(2**n, dtype=complex)
    for q, c in enumerate(pauli):
        bit = (index >> (n - 1 - q)) & 1
        if c == 'Y':
            phase *= 1j*(1 - 2*bit)
        elif c == 'Z':
            phase *= 1 - 2*bit
        elif c not in 'IX':
            raise ValueError("a Pauli string uses I, X, Y, Z")
    return index ^ flip, phase

class PauliOperator:
    """sum of Pauli strings applied to state vectors (last axis = 2^n), without building a matrix"""
    def __init__(self, terms):
        self.terms = [(complex(c), p.upper()) for c, p in terms]
        self.n = len(self.terms[0][1])
        self._diagonal = np.zeros(2**self.n, dtype=complex)
        self._actions = []
        flips = {}
        for c, p in self.terms:                     # the strings with the same flips share one permutation
            target, phase = pauli_action(p)
            key = int(target[0])
            if key in flips:
                flips[key][1][:] += c*phase
            else:
                flips[key] = [target, c*phase]
        for key, (target, phase) in flips.items():
            if key == 0:
                self._diagonal = phase
            else:
                self._actions.append((target, phase))

    def apply(self, psi):
        out = psi*self._diagonal
        for target, phase in self._actions:
            out = out + (psi*phase)[..., target]    # the flip is its own inverse
        return out

class PauliCircuit:
    def __init__(self, qubit_num, reference=None):
        """reference: initial bitstring (default 0...0)"""
        self.qubit_num = qubit_num
        self.reference = '0'*qubit_num if reference is None else reference
        if len(self.reference) != qubit_num or set(self.reference) - set('01'):
            raise ValueError("the reference must have one bit per qubit")
        self.ops = []                               # ('rotation', pauli, parameter, coefficient) or ('gate', name, qubits)
        self.n_params = 0
        self._cache = {}

    # ---- construction
    def new_parameter(self):
        self.n_params += 1
        return self.n_params - 1

    def rotation(self, pauli, parameter=None, coefficient=1.0):
        """exp(-i coefficient theta P/2); pauli: full string or {qubit: letter}; parameter: None = a new one"""
        if isinstance(pauli, dict):
            pauli = ''.join(pauli.get(q, 'I') for q in range(self.qubit_num))
        if len(pauli) != self.qubit_num or set(pauli) - set('IXYZ'):
            raise ValueError("the Pauli string needs one letter I, X, Y, Z per qubit")
        parameter = self.new_parameter() if parameter is None else parameter
        self.n_params = max(self.n_params, parameter + 1)
        self.ops.append(('rotation', pauli, parameter, float(coefficient)))
        return parameter

    def gate(self, name, *qubits):
        """fixed gate: H, X, S, SDG, CNOT, CZ"""
        if name not in ('H', 'X', 'S', 'SDG', 'CNOT', 'CZ'):
            raise ValueError("the fixed gates are H, X, S, SDG, CNOT and CZ")
        self.ops.append(('gate', name, tuple(int(q) for q in qubits)))

    def extended(self):
        """a copy that can be extended without changing this circuit"""
        new = PauliCircuit(self.qubit_num, self.reference)
        new.ops, new.n_params, new._cache = list(self.ops), self.n_params, self._cache
        return new

    # ---- simulation (vectorized over leading axes)
    def _action(self, pauli):
        if pauli not in self._cache:
            self._cache[pauli] = pauli_action(pauli)
        return self._cache[pauli]

    def _apply(self, psi, op, theta, inverse=False):
        if op[0] == 'rotation':
            angle = op[3]*theta[op[2]]/2*(-1 if inverse else 1)
            target, phase = self._action(op[1])
            return np.cos(angle)*psi - 1j*np.sin(angle)*(psi*phase)[..., target]
        n, (name, qubits) = self.qubit_num, op[1:]
        if name == 'CZ' or name == 'CNOT':
            index = np.arange(2**n)
            control, other = ((index >> (n - 1 - q)) & 1 for q in qubits)
            if name == 'CZ':
                return psi*(1 - 2*(control & other))
            return psi[..., index ^ (control << (n - 1 - qubits[1]))]
        M = _FIXED[name].conj().T if inverse else _FIXED[name]
        q = qubits[0]
        view = psi.reshape(psi.shape[:-1] + (2**q, 2, -1))
        return np.einsum('ab,...ibj->...iaj', M, view).reshape(psi.shape)

    def initial_state(self):
        psi = np.zeros(2**self.qubit_num, dtype=complex)
        psi[int(self.reference, 2)] = 1
        return psi

    def state(self, theta, initial=None):
        """state vector; initial: other initial state(s), shape (..., 2^n)"""
        theta = np.asarray(theta, dtype=float)
        if len(theta) != self.n_params:
            raise ValueError(f"{self.n_params} parameters are needed")
        psi = self.initial_state() if initial is None else np.asarray(initial, dtype=complex)
        for op in self.ops:
            psi = self._apply(psi, op, theta)
        return psi

    def value_and_gradient(self, theta, operator, initial=None, weights=None):
        """(<operator>, gradient); operator: PauliOperator, Hamiltonian list, or a function psi -> O psi (O Hermitian)
        with a batch of initial states (B, 2^n): the values have shape (B,) and the gradient is that of sum(weights*values)"""
        theta = np.asarray(theta, dtype=float)
        apply = operator if callable(operator) else (operator if isinstance(operator, PauliOperator)
                                                     else PauliOperator(operator)).apply
        psi = self.state(theta, initial)
        lam = apply(psi)
        value = np.real(np.sum(psi.conj()*lam, axis=-1))
        if weights is not None:
            lam = lam*np.asarray(weights)[..., None]
        gradient = np.zeros(self.n_params)
        for op in reversed(self.ops):
            if op[0] == 'rotation':
                target, phase = self._action(op[1])       # d/dtheta = c Im <lambda|P|psi>
                gradient[op[2]] += op[3]*float(np.imag(np.sum(lam.conj()*(psi*phase)[..., target])))
            psi = self._apply(psi, op, theta, inverse=True)
            lam = self._apply(lam, op, theta, inverse=True)
        return (float(value) if np.ndim(value) == 0 else value), gradient

    def jacobian(self, theta):
        """d|psi>/dtheta_k, shape (n_params, 2^n) (for the quantum natural gradient)"""
        theta = np.asarray(theta, dtype=float)
        J = np.zeros((self.n_params, 2**self.qubit_num), dtype=complex)
        psi = self.initial_state()
        for op in self.ops:
            psi = self._apply(psi, op, theta)
            J = self._apply(J, op, theta)
            if op[0] == 'rotation':
                target, phase = self._action(op[1])
                J[op[2]] += -0.5j*op[3]*(psi*phase)[target]
        return J

    def metric(self, theta):
        """Fubini-Study metric Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>)"""
        J, psi = self.jacobian(theta), self.state(theta)
        a = J.conj() @ psi
        return np.real(J.conj() @ J.T - np.outer(a, a.conj()))

    # ---- the same circuit with Qsun gates
    def circuit(self, theta):
        """Qsun Wavefunction (drawing, noise, compilation, OpenQASM)"""
        theta = np.asarray(theta, dtype=float)
        if len(theta) != self.n_params:
            raise ValueError(f"{self.n_params} parameters are needed")
        circuit = Qubit(self.qubit_num)
        for q, b in enumerate(self.reference):
            if b == '1':
                X(circuit, q)
        single = {'X': RX, 'Y': RY, 'Z': RZ}
        for op in self.ops:
            if op[0] == 'gate':
                name, q = op[1], op[2]
                if name == 'CNOT':
                    CNOT(circuit, *q)
                elif name == 'CZ':
                    CPhase(circuit, *q, np.pi)
                elif name == 'SDG':
                    Phase(circuit, q[0], -np.pi/2)
                else:
                    {'H': H, 'X': X, 'S': S}[name](circuit, q[0])
                continue
            angle, support = op[3]*theta[op[2]], [q for q, c in enumerate(op[1]) if c != 'I']
            if len(support) == 0:
                continue                                     # a global phase
            if len(support) == 1:
                single[op[1][support[0]]](circuit, support[0], angle)
                continue
            for q in support:                                # rotate X and Y to Z
                if op[1][q] == 'X':
                    H(circuit, q)
                elif op[1][q] == 'Y':
                    RX(circuit, q, np.pi/2)
            for a, b in zip(support[:-1], support[1:]):
                CNOT(circuit, a, b)
            RZ(circuit, support[-1], angle)
            for a, b in reversed(list(zip(support[:-1], support[1:]))):
                CNOT(circuit, a, b)
            for q in support:
                if op[1][q] == 'X':
                    H(circuit, q)
                elif op[1][q] == 'Y':
                    RX(circuit, q, -np.pi/2)
        return circuit

"""
fermions (Jordan-Wigner)
"""
def _multiply(a, b):
    """product of two Pauli strings: (phase, string)"""
    table = {'XY': (1j, 'Z'), 'YZ': (1j, 'X'), 'ZX': (1j, 'Y'), 'YX': (-1j, 'Z'), 'ZY': (-1j, 'X'), 'XZ': (-1j, 'Y')}
    phase, out = 1, []
    for x, y in zip(a, b):
        if x == 'I' or y == 'I' or x == y:
            out.append(y if x == 'I' else (x if y == 'I' else 'I'))
        else:
            f, c = table[x + y]
            phase *= f
            out.append(c)
    return phase, ''.join(out)

def _product(A, B):
    out = {}
    for a, x in A.items():
        for b, y in B.items():
            phase, p = _multiply(a, b)
            out[p] = out.get(p, 0) + phase*x*y
    return {p: c for p, c in out.items() if abs(c) > 1e-14}

def ladder_operator(orbital, n, dagger=False):
    """a_j (or a_j^dagger) as {Pauli string: coefficient}: Z...Z (X + iY)/2, orbital j = qubit j, |1> = occupied"""
    z, rest = 'Z'*orbital, 'I'*(n - orbital - 1)
    return {z + 'X' + rest: 0.5, z + 'Y' + rest: -0.5j if dagger else 0.5j}

def fermion_operator(terms, n):
    """[(coefficient, ((orbital, dagger), ...)), ...] -> Hamiltonian list [(coefficient, Pauli string), ...]"""
    out = {}
    for c, factors in terms:
        product = {'I'*n: 1.0}
        for orbital, dagger in factors:
            product = _product(product, ladder_operator(orbital, n, dagger))
        for p, x in product.items():
            out[p] = out.get(p, 0) + c*x
    if any(abs(np.imag(x)) > 1e-10 for x in out.values()):
        raise ValueError("the operator is not Hermitian")
    return [(float(np.real(x)), p) for p, x in sorted(out.items()) if abs(x) > 1e-12]

def excitation_generator(occupied, virtual, n, qubit=False):
    """Pauli terms of i (T - T^dagger), T = a_v1^dag a_v2^dag ... a_o2 a_o1: exp(-i theta G) = exp(theta (T - T^dagger))
    qubit=True: without the Jordan-Wigner Z strings (qubit excitations, fewer CNOTs)"""
    def ladder(q, dagger):
        op = ladder_operator(q, n, dagger)
        return {p.replace('Z', 'I'): c for p, c in op.items()} if qubit else op
    product = {'I'*n: 1.0}
    for q in virtual:
        product = _product(product, ladder(q, True))
    for q in reversed(occupied):
        product = _product(product, ladder(q, False))
    terms = {}
    for p, c in product.items():                             # i (T - T^dagger): coefficients i (c - c*)
        x = 1j*(c - np.conj(c))
        if abs(x) > 1e-14:
            terms[p] = float(np.real(x))
    return [(c, p) for p, c in sorted(terms.items())]

"""
ansaetze
"""
def hardware_efficient(qubit_num, n_layers=2, rotation='RY', entanglement='linear'):
    """same circuit as Qvqe.hardware_efficient_ansatz"""
    if rotation not in ('RY', 'RYRZ') or entanglement not in ('linear', 'circular', 'full'):
        raise ValueError("rotation must be 'RY' or 'RYRZ', entanglement 'linear', 'circular' or 'full'")
    a = PauliCircuit(qubit_num)
    for layer in range(n_layers + 1):
        if layer:
            pairs = list(combinations(range(qubit_num), 2)) if entanglement == 'full' else \
                [(i, i + 1) for i in range(qubit_num - 1)]
            if entanglement == 'circular' and qubit_num > 2:
                pairs.append((qubit_num - 1, 0))
            for i, j in pairs:
                a.gate('CNOT', i, j)
        for q in range(qubit_num):
            for letter in ('Y', 'Z')[:len(rotation)//2]:
                a.rotation({q: letter})
    return a

def brickwork(qubit_num, n_layers=2):
    """alternating layers: blocks RY RZ (x) RY RZ, CZ on the pairs (0,1)(2,3)..., then (1,2)(3,4)..., and a last RY layer
    Updated on Wednesday Dec 23, 2026: RY RZ in every layer on one qubit too (only RY before: no complex states)"""
    a = PauliCircuit(qubit_num)
    if qubit_num == 1:
        for _ in range(n_layers):
            a.rotation({0: 'Y'})
            a.rotation({0: 'Z'})
    for layer in range(n_layers):
        for start in (0, 1):
            for i in range(start, qubit_num - 1, 2):
                for q in (i, i + 1):
                    a.rotation({q: 'Y'})
                    a.rotation({q: 'Z'})
                a.gate('CZ', i, i + 1)
    for q in range(qubit_num):
        a.rotation({q: 'Y'})
    return a

def commuting_groups(hamiltonian):
    """greedy partition of the terms into sets of commuting Pauli strings (the identity is dropped)"""
    commute = lambda a, b: sum(x != 'I' and y != 'I' and x != y for x, y in zip(a, b)) % 2 == 0
    groups = []
    for c, p in hamiltonian:
        if set(p) == {'I'} or c == 0:
            continue
        kind = set(p) - {'I'}
        for g in groups:
            if g['kind'] == kind and all(commute(p, q) for _, q in g['terms']):
                g['terms'].append((c, p))
                break
        else:
            groups.append({'kind': kind, 'terms': [(c, p)]})
    return [g['terms'] for g in groups]

def hamiltonian_variational(hamiltonian, n_layers=2, initial='auto', groups=None):
    """HVA: prod_layers prod_groups exp(-i theta_{l,g} sum_{terms of g} (c/|c|_max) P/2)
    initial: 'plus' (|+>^n), 'zero', 'singlet' (products of singlets, for Heisenberg models) or a reference bitstring;
    'auto': 'singlet' when XX, YY and ZZ terms are present on an even number of qubits, otherwise 'plus'"""
    n = len(hamiltonian[0][1])
    groups = commuting_groups(hamiltonian) if groups is None else groups
    if initial == 'auto':
        kinds = {frozenset(set(p) - {'I'}) for _, p in hamiltonian if sum(c != 'I' for c in p) == 2}
        initial = 'singlet' if n % 2 == 0 and {frozenset(k) for k in 'XYZ'} <= kinds else 'plus'
    a = PauliCircuit(n, initial if set(initial) <= {'0', '1'} else ('1'*n if initial == 'singlet' else None))
    if initial == 'plus':
        for q in range(n):
            a.gate('H', q)
    elif initial == 'singlet':                               # |11> -> (|01> - |10>)/sqrt(2)
        for q in range(0, n - 1, 2):
            a.gate('H', q)
            a.gate('CNOT', q, q + 1)
    elif initial != 'zero' and not set(initial) <= {'0', '1'}:
        raise ValueError("initial must be 'auto', 'plus', 'zero', 'singlet' or a bitstring")
    for _ in range(n_layers):
        for terms in groups:
            k, largest = a.new_parameter(), max(abs(c) for c, _ in terms)
            for c, p in terms:
                a.rotation(p, k, c/largest)
    return a

def symmetry_preserving(qubit_num, n_particles=None, n_layers=2, real=False, reference=None):
    """on neighbours: hopping exp(-i t (XX + YY)/2) and interaction exp(-i s ZZ/2), then RZ phases; with real=True:
    hopping exp(-i t (YX - XY)/2) and CZ (real amplitudes, fewer parameters)
    every gate commutes with sum Z_i, so the number of 1s of the reference is conserved; without the interaction the
    circuit would only prepare free-fermion states"""
    if reference is None:
        k = qubit_num//2 if n_particles is None else n_particles
        if not 0 <= k <= qubit_num:
            raise ValueError("n_particles must be between 0 and the number of qubits")
        bits = ['0']*qubit_num                               # particles spread over the chain
        for i in range(k):
            bits[(2*i) % qubit_num if 2*i < qubit_num else (2*i - qubit_num) | 1] = '1'
        if bits.count('1') != k:
            bits = ['1']*k + ['0']*(qubit_num - k)
        reference = ''.join(bits)
    a = PauliCircuit(qubit_num, reference)
    for layer in range(n_layers):
        for start in (0, 1):
            for i in range(start, qubit_num - 1, 2):
                t = a.new_parameter()
                if real:
                    a.rotation({i: 'Y', i + 1: 'X'}, t)
                    a.rotation({i: 'X', i + 1: 'Y'}, t, -1.0)
                    a.gate('CZ', i, i + 1)
                else:
                    a.rotation({i: 'X', i + 1: 'X'}, t)
                    a.rotation({i: 'Y', i + 1: 'Y'}, t)
                    a.rotation({i: 'Z', i + 1: 'Z'})
        if not real:
            for q in range(qubit_num):
                a.rotation({q: 'Z'})
    return a

def spin_conserving_excitations(qubit_num, n_electrons, generalized=False):
    """[(occupied, virtual), ...]: single and double excitations; orbitals alternate spin up, down, up, ..."""
    orbitals = range(qubit_num)
    occupied = list(orbitals) if generalized else list(range(n_electrons))
    virtual = list(orbitals) if generalized else list(range(n_electrons, qubit_num))
    singles = [((i,), (a,)) for i in occupied for a in virtual if i != a and i % 2 == a % 2 and (not generalized or i < a)]
    doubles = [(o, v) for o in combinations(occupied, 2) for v in combinations(virtual, 2)
               if not set(o) & set(v) and sum(x % 2 for x in o) == sum(x % 2 for x in v) and (not generalized or o < v)]
    return singles + doubles

def uccsd(qubit_num, n_electrons, n_layers=1):
    """exp(theta (T - T^dagger)) for every excitation from the Hartree-Fock determinant |1...10...0>"""
    if not 0 < n_electrons < qubit_num:
        raise ValueError("the number of electrons must be between 1 and qubit_num - 1")
    a = PauliCircuit(qubit_num, '1'*n_electrons + '0'*(qubit_num - n_electrons))
    for _ in range(n_layers):
        for occupied, virtual in spin_conserving_excitations(qubit_num, n_electrons):
            k = a.new_parameter()
            for c, p in excitation_generator(occupied, virtual, qubit_num):
                a.rotation(p, k, 2*c)
    return a

ANSATZE = ('hardware_efficient', 'brickwork', 'hamiltonian_variational', 'symmetry_preserving', 'uccsd')

def build_ansatz(name, hamiltonian=None, qubit_num=None, **options):
    """ansatz by name; options: n_layers and the arguments of the function"""
    n = len(hamiltonian[0][1]) if hamiltonian is not None else qubit_num
    if name == 'hamiltonian_variational':
        if hamiltonian is None:
            raise ValueError("the Hamiltonian variational ansatz needs the Hamiltonian")
        return hamiltonian_variational(hamiltonian, **options)
    functions = {'hardware_efficient': hardware_efficient, 'brickwork': brickwork,
                 'symmetry_preserving': symmetry_preserving, 'uccsd': uccsd}
    if name not in functions:
        raise ValueError(f"the ansatz must be one of {ANSATZE}")
    return functions[name](n, **options)

def operator_pool(kind, qubit_num, hamiltonian=None, n_electrons=None):
    """list of generators [(coefficient, Pauli string), ...] for adaptive ansaetze
    'local': Y_i, Y_i Z_j and Y_i X_j (for spin models with real ground states); 'qubit_excitation' and 'fermionic':
    generalized single and double excitations (conserve the number of particles and the spin); 'qubit': the single strings
    of the qubit excitations (shorter circuits, particle number not conserved); 'hamiltonian': the terms of H"""
    n = qubit_num
    word = lambda d: ''.join(d.get(q, 'I') for q in range(n))
    if kind == 'local':
        return [[(1.0, word({i: 'Y'}))] for i in range(n)] + \
               [[(1.0, word({i: 'Y', j: c}))] for i in range(n) for j in range(n) if i != j for c in 'ZX']
    if kind in ('qubit_excitation', 'fermionic'):
        return [excitation_generator(o, v, n, qubit=kind == 'qubit_excitation')
                for o, v in spin_conserving_excitations(n, n_electrons, generalized=True)]
    if kind == 'qubit':
        strings = {p for g in operator_pool('qubit_excitation', n) for _, p in g}
        return [[(1.0, p)] for p in sorted(strings)]
    if kind == 'hamiltonian':
        if hamiltonian is None:
            raise ValueError("this pool needs the Hamiltonian")
        return [[(1.0, p)] for _, p in hamiltonian if set(p) != {'I'}]
    raise ValueError("the pool must be 'local', 'qubit', 'qubit_excitation', 'fermionic' or 'hamiltonian'")
