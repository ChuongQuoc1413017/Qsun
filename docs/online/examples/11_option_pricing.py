# title: Option pricing
# about: Price a European call with quantum amplitude estimation.
from Qsun.Qapplication.Qfinance.Qoption_pricing import EuropeanOption

option = EuropeanOption(S0=100, K=105, r=0.05, sigma=0.25, T=0.5, kind='call', n_qubits=4)
print('amplitude estimation:')
for name, value in option.quantum_price(n_count=9).items():
    print('   ', name, '=', value)
print('classical Monte Carlo with the same budget:')
print('   ', option.classical_price(n_samples=511))
