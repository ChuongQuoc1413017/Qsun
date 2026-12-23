# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

compile_circuit: a cheaper circuit with the same unitary (up to a global phase), or within epsilon of it
    level 1 : cancellation, phase folding and fusion of one-qubit gates on the original gates
    level 2 : also decomposition into CNOTs and one-qubit gates, two-qubit blocks (KAK) and Clifford resynthesis (default)
    level 3 : also the synthesis of the whole unitary for n <= 3
    every pass keeps the circuit with the lowest cost seen so far, so the cost never increases (except when the gate set or
    the device imposes more gates). The passes are repeated until nothing changes.
    objective   'two_qubit' (CNOT-equivalent count), 't_count' (arbitrary rotations, then T gates), 'depth', 'gates'
    basis       None (any Qsun gate), 'cx', 'cz', 'zyz' (CNOT, RZ, RY) or 'clifford+t' (needs epsilon > 0)
                (Updated on Tuesday Dec 22, 2026: SWAP gates could be left in 'cx' and 'clifford+t')
                (Updated on Wednesday Dec 23, 2026: 'clifford+t' has only CNOT, H, X, Y, Z, S, T and P(k pi/4))
    coupling_map: edges of the device: SWAPs are inserted (Qmapping) and `layout` tells where the qubits start and end
    epsilon     : total operator-norm error allowed; the result carries the rigorous bound `error_bound`
    zero_input  : the circuit always starts in |0...0>, which allows more simplifications
    absorb_swaps: SWAP (and the SWAP inside iSWAP) gates are not executed, the qubits are renumbered instead: qubit q of the
                  input circuit ends on qubit final_layout[q] of the compiled circuit (added on Tuesday Dec 22, 2026)
    verify      : the result is compared with the input by Qsun.Qperformance.Qverify (independent of the passes)

References: X. Xu et al., Science Bulletin 70, 4104 (2025) (compilation with the simulation of small circuits);
            Y. Nam et al., npj Quantum Inf. 4, 23 (2018) (order of the passes)
"""
import numpy as np
from Qsun.Qcompiler.Qgate_tools import as_log, circuit_metrics
from Qsun.Qcompiler.Qpeephole import cancel_gates, fuse_one_qubit, simplify_zero_input
from Qsun.Qcompiler.Qphase_folding import fold_phases
from Qsun.Qcompiler.Qblocks import resynthesize_blocks
from Qsun.Qcompiler.Qclifford import resynthesize_clifford
from Qsun.Qcompiler.Qdecompose import decompose, unitary_circuit
from Qsun.Qcompiler.Qapproximate import clifford_t, drop_small_gates, expand_rotations
from Qsun.Qcompiler.Qmapping import _relabel, route_circuit, undo_layout

OBJECTIVES = {'two_qubit': ('cx', 'rotations', 'gates', 'depth'), 't_count': ('rotations', 't', 'cx', 'gates'),
              'depth': ('two_qubit_depth', 'depth', 'cx', 'gates'), 'gates': ('gates', 'cx', 'rotations', 'depth')}
BASES = (None, 'cx', 'cz', 'zyz', 'clifford+t')

class CompilationResult:
    """circuit (Qsun.Qsimulator.Circuit), before / after (metrics), error_bound, verification (VerificationResult or None),
    initial_layout / final_layout (physical qubit of every logical qubit, None without a coupling map or absorb_swaps), passes (history)"""
    def __init__(self, original, circuit, before, after, error_bound, initial_layout, final_layout, passes, zero_input):
        self.original, self.circuit = original, circuit
        self.before, self.after = before, after
        self.error_bound = float(error_bound)
        self.initial_layout, self.final_layout = initial_layout, final_layout
        self.passes = passes
        self.zero_input = zero_input
        self.verification = None
        self.spare = {}                            # {physical qubit without a logical qubit: where the SWAPs bring it}

    def restored(self):
        """(original, compiled) as circuits on the same qubits: the original is relabelled by the initial layout, and SWAPs
        bring the qubits of the compiled circuit back from the final layout
        Updated on Wednesday Dec 23, 2026: the spare qubits of the device too (correct circuits were rejected)"""
        from Qsun.Qsimulator import Circuit
        if self.initial_layout is None:
            return self.original, self.circuit
        n = self.circuit.qubit_num
        return (Circuit.from_log(n, [_relabel(e, self.initial_layout) for e in self.original.visual]),
                Circuit.from_log(n, list(self.circuit.visual) + undo_layout(list(self.initial_layout) + list(self.spare),
                                                                             list(self.final_layout) + list(self.spare.values()))))

    def verify(self, method='auto', **options):
        """compare the compiled circuit with the original one (Qsun.Qperformance.Qverify.circuit_equivalence)"""
        from Qsun.Qperformance.Qverify import circuit_equivalence
        a, b = self.restored()
        if self.error_bound > 0:
            options.setdefault('epsilon', self.error_bound + 1e-7)
        self.verification = circuit_equivalence(a, b, method=method, zero_input=self.zero_input, **options)
        return self.verification

    def summary(self):
        """table of the metrics before and after"""
        lines = [f"{'metric':<16}{'before':>9}{'after':>9}"]
        lines += [f"{k:<16}{self.before[k]:>9}{self.after[k]:>9}" for k in self.before]
        if self.error_bound:
            lines.append(f"error bound (operator norm): {self.error_bound:.3g}")
        if self.initial_layout is not None:
            lines.append(f"layout: {self.initial_layout} -> {self.final_layout}")
        lines.append(f"verification: {self.verification.summary() if self.verification is not None else 'not done'}")
        return '\n'.join(lines)

    def __repr__(self):
        return f"CompilationResult(cx {self.before['cx']} -> {self.after['cx']}, gates {self.before['gates']} -> " \
               f"{self.after['gates']}, depth {self.before['depth']} -> {self.after['depth']})"

def _expand_swaps(log):
    """every SWAP gate as three CNOTs"""
    out = []
    for entry in log:
        if entry[2:3] == ['SWAP']:
            a, b = entry[:2]
            out += [[a, b, 'CX'], [b, a, 'CX'], [a, b, 'CX']]
        else:
            out.append(entry)
    return out

def _optimize(log, n, objective, level, history, label='', connected=False, zero_input=False, max_rounds=10, swaps=True):
    """repeat the exact passes; connected: keep only the passes that use the same pairs of qubits;
    swaps=False: SWAP gates are not in the gate set (the Clifford pass writes them)"""
    keys = OBJECTIVES[objective]
    cost = lambda m: tuple(m[k] for k in keys)
    best = log
    best_metrics = circuit_metrics(log)
    passes = [('cancel_gates', cancel_gates), ('fold_phases', lambda l: fold_phases(l, n))]
    if zero_input:
        passes.insert(0, ('simplify_zero_input', lambda l: simplify_zero_input(l, n)))
    if level >= 2 and not connected:
        clifford = lambda l: resynthesize_clifford(l, n, cost)
        passes.append(('resynthesize_clifford', clifford if swaps else lambda l: _expand_swaps(clifford(l))))
    if level >= 2:
        passes.append(('resynthesize_blocks', lambda l: resynthesize_blocks(l, objective)))
    passes += [('fuse_one_qubit', fuse_one_qubit), ('cancel_gates', cancel_gates)]
    for _ in range(max_rounds):
        start = cost(best_metrics)
        for name, f in passes:
            new = f(best)
            metrics = circuit_metrics(new)
            if cost(metrics) <= cost(best_metrics):
                if cost(metrics) < cost(best_metrics):
                    history.append((label + name, metrics))
                best, best_metrics = new, metrics
        if cost(best_metrics) >= start:
            break
    return best

def absorb_swap_gates(log, n):
    """(log without SWAP gates, wires): qubit q of the original circuit ends on wire wires[q]"""
    wires, out = list(range(n)), []
    for entry in log:
        name = next(v for v in entry if isinstance(v, str))
        if name in ('SWAP', 'ISWAP'):
            a, b = (int(q) for q in entry[:2])
            if name == 'ISWAP':                              # iSWAP = SWAP (S x S) CZ
                out += [[wires[a], wires[b], 'CP', np.pi], [wires[a], 'S'], [wires[b], 'S']]
            wires[a], wires[b] = wires[b], wires[a]
        else:
            out.append(_relabel(entry, wires))
    return out, wires

def compile_circuit(circuit, level=2, objective='two_qubit', basis=None, coupling_map=None, epsilon=0.0, zero_input=False,
                    verify=True, initial_layout=None, trials=8, seed=0, absorb_swaps=False):
    """CompilationResult of a Qsun circuit or of a lazy Circuit (see the header for the options)"""
    from Qsun.Qsimulator import Circuit
    if objective not in OBJECTIVES:
        raise ValueError(f"objective must be one of {tuple(OBJECTIVES)}")
    if basis not in BASES:
        raise ValueError(f"basis must be one of {BASES}")
    if level not in (1, 2, 3):
        raise ValueError("level must be 1, 2 or 3")
    if epsilon < 0 or basis == 'clifford+t' and epsilon == 0:
        raise ValueError("epsilon must be positive for the basis 'clifford+t', and not negative otherwise")
    if getattr(circuit, 'noise', None) is not None:
        raise ValueError("compile the ideal circuit: a noise model depends on the gates")
    from Qsun.Qmeas import warn_collapsed
    warn_collapsed(circuit, 'compile_circuit')
    n, original = as_log(circuit)
    if basis == 'clifford+t':
        objective = 't_count'
    cost = lambda log: tuple(circuit_metrics(log)[k] for k in OBJECTIVES[objective])
    before = circuit_metrics(original)
    history, bound = [], 0.0
    given, wires = original, None
    if absorb_swaps:
        original, wires = absorb_swap_gates(original, n)
        if coupling_map is None and cost(original) > cost(given):
            original, wires = given, list(range(n))        # an iSWAP costs less than its phase gates for some objectives
        history.append(('absorb_swaps', circuit_metrics(original)))
    log = _optimize(original, n, objective, level, history, zero_input=zero_input)
    fixed = basis is not None or coupling_map is not None          # the gate set is imposed
    if level >= 2 or fixed:
        try:
            candidates = [_optimize(decompose(l), n, objective, level, history, 'cx: ', zero_input=zero_input, swaps=not fixed)
                          for l in ((original, log) if log != original else (log,))]
        except ValueError:                         # a large black box
            if fixed:
                raise
            candidates = []
        log = min(candidates if fixed else candidates + [log], key=cost)
    if level == 3 and 2 <= n <= 3:
        from Qsun.Qperformance.Qverify import circuit_unitary
        U = circuit_unitary(Circuit.from_log(n, log))
        new = _optimize(unitary_circuit(U, range(n)), n, objective, level, history, 'unitary: ', zero_input=zero_input,
                        swaps=not fixed)
        log = min((log, new), key=cost)
    if epsilon > 0 and basis != 'clifford+t':
        new, error = drop_small_gates(log, epsilon)
        if error > 0:
            log, bound = new, error
            history.append(('drop_small_gates', circuit_metrics(log)))
        if level >= 2 and epsilon - bound > 0:
            new, error = resynthesize_blocks(log, objective, epsilon=epsilon - bound)
            if cost(new) <= cost(log):
                log, bound = new, bound + error
                history.append(('approximate_blocks', circuit_metrics(log)))
        log = _optimize(log, n, objective, level, history, zero_input=zero_input, swaps=not fixed)
    first = final = None
    moved = {}
    size = n
    if coupling_map is not None:
        coupling_map = [tuple(int(q) for q in e) for e in coupling_map]
        size = max([n] + [q + 1 for e in coupling_map for q in e])
        log, first, final = route_circuit(log, n, coupling_map, initial_layout, trials, seed)
        where = list(range(size))                  # content of every physical qubit after the SWAPs
        for entry in log:
            if entry[-1] == 'SWAP':
                a, b = entry[:2]
                where[a], where[b] = where[b], where[a]
        moved = {p: q for q, p in enumerate(where) if p not in first}
        history.append(('route_circuit', circuit_metrics(log)))
        log = _optimize(decompose(log), size, objective, level, history, 'mapped: ', connected=True,
                        zero_input=zero_input)
    if basis == 'clifford+t':
        log, bound = clifford_t(log, epsilon)
        history.append(('clifford_t', circuit_metrics(log)))
        for f in (lambda l: fold_phases(l, size), fuse_one_qubit, cancel_gates):
            new = f(log)
            log = new if cost(new) <= cost(log) else log
        log = expand_rotations(log)
    elif basis in ('cz', 'zyz'):
        log = decompose(log, basis)
    if wires is not None:                          # the wires of the routed circuit are the ones of `original`
        first = list(range(n)) if first is None else first
        final = wires if final is None else [final[w] for w in wires]
    result = CompilationResult(Circuit.from_log(n, given), Circuit.from_log(size, log), before, circuit_metrics(log), bound,
                               first, final, history, zero_input)
    result.spare = moved
    if verify:
        try:
            result.verify()
        except ValueError as error:                # too large to be decided
            history.append((f"verification not possible: {error}", result.after))
        if result.verification is not None and not result.verification.accepted:
            raise ArithmeticError("the compiled circuit is not equivalent to the original one: " +
                                  result.verification.summary())
    return result
