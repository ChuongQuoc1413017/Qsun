# title: Quantum network
# about: Route entanglement through 25 nodes, then protect a qubit with the Steane code.
from Qsun.Qnetwork import RepeaterChain, route, steane_code, waxman_network

net = waxman_network(25, size=100, seed=7, coherence_time=0.05, gate_fidelity=0.995, p_detect=0.8)
best = route(net, 0, 13, metric='fidelity')
print('best path:', best['path'])
print('end-to-end fidelity:', round(best['fidelity'], 4))

chain = RepeaterChain.from_path(net, best['path'])
print('with memories that decay:', round(chain.simulate(2000, cutoff=0.002, seed=1)['mean_fidelity'], 4))

rate = steane_code().logical_error_rate(0.0025, 0.0025, 0.0025, n_shots=50000, seed=0)
print('Steane code, 0.75 % errors per qubit: logical error rate', rate['logical_error_rate'])
