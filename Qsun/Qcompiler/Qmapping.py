# -*- coding: utf-8 -*-
"""
Created on Tuesday Dec 22, 2026

Qubit mapping: circuits for a device where two-qubit gates exist only on the edges of a coupling graph
    layout[l] = physical qubit of the logical qubit l; SWAP gates move the logical qubits until every gate acts on an edge
    SABRE heuristic: among the SWAPs that touch the front layer F (gates ready to run) take the one with the smallest
        max(decay) [ sum_F D(q1, q2)/|F| + 0.5 sum_E D(q1, q2)/|E| ],   E = the next gates, D = distance on the graph
    the initial layout comes from routing the circuit forward and backward, for several random starts
    routed circuit = (relabelled circuit) followed by the permutation initial_layout -> final_layout

Reference: G. Li, Y. Ding, Y. Xie, ASPLOS 2019, 1001 (SABRE)
"""
import numpy as np
from Qsun.Qnoise.Qnoise_model import entry_qubits

def coupling_edges(kind, *size):
    """edges of a 'line' (n), 'ring' (n), 'grid' (rows, columns), 'star' (n) or 'full' (n) device"""
    if kind == 'grid':
        r, c = size
        return [(i*c + j, i*c + j + 1) for i in range(r) for j in range(c - 1)] + \
               [(i*c + j, i*c + c + j) for i in range(r - 1) for j in range(c)]
    n, = size
    if kind == 'line':
        return [(i, i + 1) for i in range(n - 1)]
    if kind == 'ring':
        return [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)][:n - 1]
    if kind == 'star':
        return [(0, i) for i in range(1, n)]
    if kind == 'full':
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    raise ValueError("kind must be 'line', 'ring', 'grid', 'star' or 'full'")

def distances(edges, size):
    """all-pairs distances of the coupling graph (breadth-first search by boolean matrix products)"""
    A = np.zeros((size, size), bool)
    for a, b in edges:
        A[a, b] = A[b, a] = True
    D = np.full((size, size), np.inf)
    np.fill_diagonal(D, 0)
    front, k = np.eye(size, dtype=bool), 0
    while front.any():
        k += 1
        reach = (front.astype(np.float32) @ A.astype(np.float32)) > 0
        front = reach & np.isinf(D)
        D[front] = k
    return D

def _relabel(entry, layout):
    k = len(entry_qubits(entry)[1])
    return [int(layout[q]) for q in entry[:k]] + list(entry[k:])

def _route(gates, layout, D, neighbours, rng, look_ahead=20):
    """one SABRE pass: (routed log, final layout); gates: list of (qubits, entry)"""
    layout = np.array(layout)
    content = {int(p): l for l, p in enumerate(layout)}
    queue = {}
    for i, (qs, _) in enumerate(gates):
        for q in qs:
            queue.setdefault(q, []).append(i)
    head = {q: 0 for q in queue}
    ready = lambda i: all(queue[q][head[q]] == i for q in gates[i][0])
    front = sorted({queue[q][0] for q in queue if ready(queue[q][0])})
    out, decay, stuck = [], np.ones(len(D)), 0
    pointer, two = 0, [i for i, (qs, _) in enumerate(gates) if len(qs) == 2]
    finished = np.zeros(len(gates), bool)
    def swap(a, b):
        out.append([int(a), int(b), 'SWAP'])
        la, lb = content.pop(a, None), content.pop(b, None)
        for l, p in ((la, b), (lb, a)):
            if l is not None:
                content[p] = l
                layout[l] = p
    while front:
        run = [i for i in front if len(gates[i][0]) == 1 or D[layout[gates[i][0][0]], layout[gates[i][0][1]]] == 1]
        if run:
            for i in run:
                qs, entry = gates[i]
                out.append(_relabel(entry, layout))
                finished[i] = True
                front.remove(i)
                for q in qs:
                    head[q] += 1
                for q in qs:
                    if head[q] < len(queue[q]) and ready(queue[q][head[q]]) and queue[q][head[q]] not in front:
                        front.append(queue[q][head[q]])
            decay[:] = 1
            stuck = 0
            continue
        F = np.array([gates[i][0] for i in front])
        if stuck > 3*len(D):                       # no progress: move the first gate along a shortest path
            a, b = (int(layout[q]) for q in F[0])
            while D[a, b] > 1:
                c = min(neighbours[a], key=lambda p: D[p, b])
                swap(a, c)
                a = c
            stuck = 0
            continue
        while pointer < len(two) and finished[two[pointer]]:
            pointer += 1
        ahead = [i for i in two[pointer:pointer + look_ahead + len(front)] if i not in front and not finished[i]][:look_ahead]
        E = np.array([gates[i][0] for i in ahead]).reshape(-1, 2)
        moves = sorted({tuple(sorted((int(layout[q]), p))) for q in F.ravel() for p in neighbours[int(layout[q])]})
        scores = []
        for a, b in moves:
            move = np.arange(len(D))
            move[a], move[b] = b, a
            new = move[layout]
            h = D[new[F[:, 0]], new[F[:, 1]]].mean()
            if len(E):
                h += 0.5*D[new[E[:, 0]], new[E[:, 1]]].mean()
            scores.append(max(decay[a], decay[b])*h)
        scores = np.array(scores)
        a, b = moves[rng.choice(np.flatnonzero(scores <= scores.min() + 1e-12))]
        swap(a, b)
        decay[[a, b]] += 0.001
        stuck += 1
    return out, layout

def route_circuit(log, n, coupling_map, initial_layout=None, trials=8, seed=0):
    """(routed log, initial layout, final layout) with the fewest SWAPs over the trials; gates on at most two qubits
    coupling_map: edges (a, b) of the device (both directions allowed), with at least n qubits"""
    edges = [tuple(int(q) for q in e) for e in coupling_map]
    size = max([n] + [q + 1 for e in edges for q in e])
    gates = []
    for entry in log:
        qs = list(entry_qubits(entry)[1])
        if len(qs) > 2:
            raise ValueError("decompose the gates on three qubits or more before the mapping")
        gates.append((qs, list(entry)))
    D = distances(edges, size)
    if np.isinf(D).any():
        raise ValueError("the coupling graph is not connected")
    neighbours = [np.flatnonzero(D[p] == 1).tolist() for p in range(size)]
    rng = np.random.default_rng(seed)
    if initial_layout is not None and (len(initial_layout) != n or len(set(initial_layout)) != n or
                                       max(initial_layout) >= size or min(initial_layout) < 0):
        raise ValueError("initial_layout needs a different physical qubit for every logical qubit")
    best = None
    for trial in range(1 if initial_layout is not None else trials):
        if initial_layout is not None:
            layout = np.array(initial_layout)
        else:
            layout = np.arange(n) if trial == 0 else rng.permutation(size)[:n]
            if trial:
                for _ in range(2):                 # forward and backward passes improve the initial layout
                    layout = _route(gates, layout, D, neighbours, rng)[1]
                    layout = _route(gates[::-1], layout, D, neighbours, rng)[1]
        out, final = _route(gates, layout, D, neighbours, rng)
        if best is None or len(out) < len(best[0]):
            best = (out, np.array(layout), final)
        if len(best[0]) == len(gates):
            break
    out, first, final = best
    return out, [int(p) for p in first], [int(p) for p in final]

def undo_layout(initial_layout, final_layout):
    """SWAP gates that bring every logical qubit from its final to its initial physical position"""
    where, swaps = {int(p): l for l, p in enumerate(final_layout)}, []
    for l, goal in enumerate(initial_layout):
        now = next(p for p, m in where.items() if m == l)
        if now != goal:
            swaps.append([now, int(goal), 'SWAP'])
            other = where.pop(goal, None)
            del where[now]
            where[int(goal)] = l
            if other is not None:
                where[now] = other
    return swaps
