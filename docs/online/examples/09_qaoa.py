# title: QAOA for Max-Cut
# about: Cut a graph of 5 nodes into two groups with as many cut edges as possible.
from Qsun.Qapplication.Qoptimization import QAOA, brute_force, maxcut_qubo, qubo_diagonal

edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (3, 4), (4, 1)]
Q = maxcut_qubo(5, edges)
print('optimum:', brute_force(Q))

qaoa = QAOA(qubo_diagonal(Q), p=3, iterations=80, seed=0).run()
cut = sum(qaoa.best_bitstring_[a] != qaoa.best_bitstring_[b] for a, b in edges)
print('QAOA:   ', qaoa.best_bitstring_, 'cuts', cut, 'of', len(edges), 'edges')
print('probability of an optimal cut:', round(float(qaoa.success_probability_), 3))
