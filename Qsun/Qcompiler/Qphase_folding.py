# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Phase folding (rotation merging): fewer T gates and Z rotations
    in the sum over paths of a circuit every qubit carries a parity (XOR) of path variables: X and CNOT update it, H and
    the other gates introduce a new variable. A phase gate on a qubit with parity p multiplies the path by
    exp(i theta p(x)), so all the phase gates that see the same parity can be merged into the first one, however far
    apart they are:   exp(i a p) ... exp(i b p) = exp(i (a + b) p) ...,   and exp(i b (1 - p)) = e^{ib} exp(-i b p)
    CNOTs and H gates are not changed: the CNOT count stays the same, the T count can only decrease
    e.g. the 14 T gates of two Toffoli gates with the same controls and different targets become 8
    cost O(gates), parities are Python integers used as bit masks

References: M. Amy, D. Maslov, M. Mosca, IEEE TCAD 33, 1476 (2014) (phase polynomials, T-par);
            Y. Nam et al., npj Quantum Inf. 4, 23 (2018); A. Kissinger and J. van de Wetering, Phys. Rev. A 102, 022406 (2020)
"""
from Qsun.Qcompiler.Qgate_tools import Gate, axis_angle, axis_gate

def fold_phases(log, n):
    """merge all the one-qubit Z rotations that act on the same parity (exact, up to a global phase)"""
    parity = [1 << q for q in range(n)]            # bit mask of path variables carried by every qubit
    constant = [0]*n
    fresh = n
    out, phases = [], {}                           # parity -> [position, constant at that position, angle, names]
    for entry in log:
        g = Gate(entry)
        axis = axis_angle(g.name, g.extras) if len(g.qubits) == 1 else None
        if axis is not None and axis[0] == 'Z':
            q = g.qubits[0]
            if parity[q] == 0:                     # constant: global phase
                continue
            found = phases.get(parity[q])
            if found is None:
                phases[parity[q]] = [len(out), constant[q], axis[1], {g.name}]
                out.append([q])                    # placeholder, filled at the end
            else:
                found[2] += axis[1] if constant[q] == found[1] else -axis[1]
                found[3].add(g.name)
            continue
        out.append(entry)
        if g.name == 'X':
            constant[g.qubits[0]] ^= 1
        elif g.name == 'CX':
            c, t = g.qubits
            parity[t] ^= parity[c]
            constant[t] ^= constant[c]
        elif g.name == 'SWAP':
            a, b = g.qubits
            parity[a], parity[b] = parity[b], parity[a]
            constant[a], constant[b] = constant[b], constant[a]
        elif g.name == 'Y':
            constant[g.qubits[0]] ^= 1
        else:
            for q in g.qubits:
                if g.types[q] not in ('Z', 'I'):   # controls and diagonal gates keep the parity
                    parity[q], constant[q] = 1 << fresh, 0
                    fresh += 1
    for position, _, angle, names in phases.values():
        out[position] = axis_gate('Z', angle, out[position][0], 'RZ' if names == {'RZ'} else None)
    return [e for item in out for e in (item if item == [] or isinstance(item[0], list) else [item])]
