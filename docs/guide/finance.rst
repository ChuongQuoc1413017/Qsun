.. _finance-qsunqfinance:

Quantum finance
===============

.. rst-class:: module-line

Package ``Qsun.Qapplication.Qfinance`` · :doc:`API reference </api/finance>` · `Example notebook <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_Finance_Qsun.ipynb>`__ · `Recent methods <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_Finance_Recent_Qsun.ipynb>`__

Option pricing, portfolio selection and risk analysis with amplitude estimation and quantum optimization, next to their classical baselines.

Each application is its own sub-package. They share these modules:

- ``Qdistributions``: discretized log-normal, normal and correlated distributions.
- ``Qestimation``: amplitude estimation alongside a classical Monte Carlo baseline. ``quantum_expectation(..., method='qpe' | 'iae')`` and ``estimate_objective(circuit, objective)`` work on any prepared circuit.
- ``Qiterative_estimation``: ``iterative_amplitude_estimation``. It needs no phase estimation, so there is no counting register and no QFT. Each round runs only Q^k A|0⟩ and measures it. Rounds stop once the interval on a is narrower than 2ε, at confidence 1 − α (Clopper–Pearson or Chernoff–Hoeffding intervals).
- ``Qstate_preparation``: circuits built from Qsun gates.

  - ``load_distribution`` / ``distribution_circuit``: a Grover–Rudolph tree with Möttönen multiplexors, using 2ⁿ − 1 RY and 2ⁿ − 2 CNOT gates.
  - ``payoff_rotation``: exact. ``linear_rotation``: O(n) controlled RY.
  - ``comparator``.
  - ``european_call_circuit``: the full operator A of a call on n + 2 qubits.

.. list-table::
   :header-rows: 1

   * - Sub-package
     - Main classes
     - Application
     - Quantum method
   * - ``Qfinance.Qoption_pricing``
     - ``EuropeanOption``, ``BasketOption``, ``black_scholes``, ``QSPOption``, ``SchrodingerisedOption``, ``PathOption``, ``BermudanOption``, ``quantum_greeks``
     - European call, put and digital options, and basket options on two correlated assets; local volatility, Asian, lookback, barrier and Bermudan options, Greeks
     - Amplitude estimation, about 1/M error vs 1/√M for Monte Carlo
   * - ``Qfinance.Qportfolio``
     - ``PortfolioOptimizer``, ``markowitz_qubo``, ``random_market``, ``returns_from_prices``, ``ETFOptimizer``
     - Markowitz mean-variance selection of exactly B assets, efficient frontier; ETF construction with inequality constraints
     - QAOA (penalty), QWOA (walk on the feasible portfolios), CVaR-VQE, Grover Adaptive Search
   * - ``Qfinance.Qrisk``
     - ``RiskAnalysis``, ``portfolio_loss_distribution``, ``CVaROptimizer``
     - Expected loss, CDF, Value at Risk (bisection) and CVaR of a loss distribution; portfolio with the smallest CVaR
     - Amplitude estimation
   * - ``Qfinance.Qcredit_risk``
     - ``CreditRiskAnalysis``
     - Loss of a loan portfolio under the Gaussian conditional-independence (Vasicek) model
     - Amplitude estimation
   * - ``Qfinance.Qgenerative``
     - ``QuantumCopula``
     - Dependence between assets, synthetic scenarios
     - Quantum circuit Born machine with uniform marginals
   * - ``Qfinance.Qfraud_detection``
     - ``QuantumOneClassSVM``, ``average_precision``
     - Unsupervised detection of rare frauds
     - Data re-uploading quantum kernel
   * - ``Qfinance.Qforecasting``
     - ``VolatilityReservoir``, ``HARModel``, ``qlike``
     - Realized-volatility forecasts
     - Quantum reservoir computing

.. figure:: ../../examples/finance_workflow.png
   :class: workflow
   :alt: Workflow of Qsun.Qapplication.Qfinance

   From market data to a price or a risk with ``Qsun.Qapplication.Qfinance``.

Example
-------

.. code:: python

   from Qsun.Qapplication.Qfinance.Qoption_pricing import EuropeanOption
   from Qsun.Qapplication.Qfinance.Qportfolio import PortfolioOptimizer, random_market
   from Qsun.Qapplication.Qfinance.Qrisk import RiskAnalysis, portfolio_loss_distribution
   from Qsun.Qapplication.Qfinance.Qcredit_risk import CreditRiskAnalysis

   option = EuropeanOption(S0=100, K=105, r=0.05, sigma=0.25, T=0.5, kind='call', n_qubits=4)
   print(option.quantum_price(n_count=9))        # price, exact price on the grid, Black-Scholes, error bound, oracle calls
   print(option.classical_price(n_samples=511))  # Monte Carlo with the same budget is about 10x less accurate
   print(option.quantum_price(method='iae', epsilon=0.002, alpha=0.05))   # iterative AE: n_qubits + 1 qubits, a confidence interval
   print(option.quantum_price_circuit(c=0.1, epsilon=0.0005))             # IAE on the gate-level circuit (distribution + comparator + rotation)

   from Qsun.Qapplication.Qfinance import distribution_circuit, iterative_amplitude_estimation
   circuit = distribution_circuit(option.probabilities)                   # RY + CNOT gates: amplitudes sqrt(p)
   print(circuit.circuit_text())

   mu, sigma = random_market(6, seed=4)
   portfolio = PortfolioOptimizer(mu, sigma, risk_factor=0.5, budget=3)
   print(portfolio.solve_exact()['selection'], portfolio.solve_qwoa(p=3)['selection'], portfolio.solve_vqe()['selection'])

   losses, probabilities = portfolio_loss_distribution([0.5, 0.3, 0.2], mu[:3], sigma[:3, :3], value=1000, n_qubits=5)
   risk = RiskAnalysis(losses, probabilities)
   print(risk.var_quantum(alpha=0.95, n_count=9), risk.cvar(0.95))

   credit = CreditRiskAnalysis(default_probabilities=[0.15, 0.25, 0.1, 0.2], sensitivities=[0.1, 0.05, 0.2, 0.15],
                               loss_given_default=[1, 2, 1.5, 1], n_z=3)
   print(credit.expected_loss_quantum(n_count=8), credit.var_quantum(0.95, n_count=9))

Recent methods
--------------

Added in December 2026. Each one is checked against a closed form, an enumeration or a classical solution of the same discretized problem.

.. figure:: ../../examples/finance_recent_workflow.png
   :class: workflow
   :alt: Workflow of the recent methods of Qsun.Qapplication.Qfinance

   From a financial problem to an answer with the recent methods, always next to a reference.

.. code:: python

   import numpy as np
   from Qsun.Qapplication.Qfinance.Qoption_pricing import (QSPOption, SchrodingerisedOption, PathOption, BermudanOption,
                                                           quantum_greeks)

   print(QSPOption(100, 105, 0.05, 0.25, 0.5, degree=12).quantum_price(epsilon=0.002, seed=0)['price'])     # about 6.0
   local = SchrodingerisedOption(100, 105, 0.05, lambda S: 0.25*(100/S)**0.5, 0.5, n_qubits=5)               # sigma(S)
   print(local.quantum_price()['price'], local.exact_price())
   print(PathOption(100, 100, 0.05, 0.2, 1, 'asian').quantum_price(epsilon=0.005, seed=0)['price'])
   print(BermudanOption(100, 100, 0.05, 0.2, 1, 'put').quantum_price(epsilon=0.005, seed=0)['price'])
   print(quantum_greeks(100, 105, 0.05, 0.25, 0.5, n_qubits=5, seed=0))      # delta, vega, rho and the closed forms

   from Qsun.Qapplication.Qfinance.Qrisk import CVaROptimizer
   from Qsun.Qapplication.Qfinance.Qportfolio import ETFOptimizer, random_etf
   returns = np.random.default_rng(0).normal(0.01, 0.05, (16, 3))            # 16 scenarios, 3 assets
   print(CVaROptimizer(returns, alpha=0.8).minimize('quantum', iterations=10, n_count=5)['weights'])
   print(ETFOptimizer(*random_etf(10, seed=0)).solve_vqa(seed=0)['selection'])

   from Qsun.Qapplication.Qfinance.Qgenerative import QuantumCopula
   from Qsun.Qapplication.Qfinance.Qfraud_detection import QuantumOneClassSVM, synthetic_transactions
   from Qsun.Qapplication.Qfinance.Qforecasting import VolatilityReservoir, realized_volatility, simulate_volatility
   data = np.random.default_rng(0).multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], 1000)
   print(QuantumCopula(2, 2, iterations=40).fit(data).sample(3, seed=0))     # new scenarios with the same dependence
   X, labels = synthetic_transactions(100, 5, 3, seed=0)
   print(QuantumOneClassSVM(nu=0.1).fit(X).score(X, labels))                 # average precision
   rv = realized_volatility(simulate_volatility(120, seed=0))
   print(VolatilityReservoir().fit(rv[:90]).evaluate(rv, 90)['mse'])

.. list-table::
   :header-rows: 1
   :widths: 24 40 36

   * - Class
     - Method
     - Main limit
   * - ``QSPOption``
     - Payoff encoded by quantum signal processing, without arithmetic (Stamatopoulos and Zeng 2024)
     - Bias of the polynomial (``polynomial_error``)
   * - ``SchrodingerisedOption``
     - Fokker–Planck equation as a Hamiltonian simulation (Guseynov et al. 2025; Jin, Liu, Yu 2024)
     - Small ``success_probability``; at most about 6 price qubits here
   * - ``PathOption``
     - Superposition of price paths (Stamatopoulos et al. 2020)
     - Dates × qubits per date, at most 16
   * - ``BermudanOption``
     - Quantum least squares Monte Carlo (Doriguello et al. 2022)
     - The errors of the successive estimations add up
   * - ``quantum_greeks``
     - Quantum gradient algorithm (Stamatopoulos et al. 2022)
     - Resolution 2⁻ⁿ with n qubits per parameter
   * - ``CVaROptimizer``
     - Quantum subgradient of CVaR (Skarlatos and Konofaos 2025)
     - Many amplitude estimations per step
   * - ``ETFOptimizer``
     - Sampling-based CVaR-VQA with local search (Agliardi et al. 2025)
     - Heuristic
   * - ``QuantumCopula``
     - Bell pairs and local unitaries (Zhu et al. 2022)
     - Heuristic training
   * - ``QuantumOneClassSVM``
     - Quantum-kernel anomaly detection (Kyriienko and Magnusson 2022)
     - Compare with ``kernel='rbf'``
   * - ``VolatilityReservoir``
     - Quantum reservoir computing (Li et al. 2026)
     - Compare with ``HARModel``

.. important::

   These are simulations of quantum algorithms. Agreement with a reference checks the algorithm; it does not show a quantum advantage. On the synthetic data of the example notebook, the classical RBF kernel detects frauds much better than the quantum kernel (mean average precision 0.53 against 0.22), and the HAR regression forecasts volatility slightly better than the quantum reservoir (mean squared error 2.83 against 3.07, × 10⁻⁴).

Volatility models, several assets, derivative risk, real data
-------------------------------------------------------------

.. code:: python

   from Qsun.Qapplication.Qfinance.Qoption_pricing import HestonOption, MultiAssetOption
   from Qsun.Qapplication.Qfinance.Qrisk import DerivativePortfolioRisk

   heston = HestonOption(100, 100, 0.02, v0=0.04, kappa=2, theta=0.05, xi=0.3, rho=-0.6, T=1)
   print(heston.quantum_price(epsilon=0.002, seed=0)['price'], heston.reference_price())
   best = MultiAssetOption([100, 100, 100], 100, 0.03, [0.2, 0.25, 0.3], 1, correlation=0.3, kind='best_of')
   print(best.exact_price(), best.classical_price(100000, seed=0))
   risk = DerivativePortfolioRisk([(-10, 'call', 100, 0.5), (-5, 'put', 95, 0.5)], 100, 0.02, 0.25, horizon=10/252)
   print(risk.cvar_quantum(0.95, quantum=False), risk.var(0.95))

.. list-table::
   :header-rows: 1
   :widths: 26 44 30

   * - Class
     - Method
     - Main limit
   * - ``HestonOption``
     - Exact moments of the variance process, all the variance paths in superposition (Heston 1993; Herman et al. 2026)
     - Trapezoidal rule for the integrated variance; at most 18 qubits
   * - ``MultiAssetOption``
     - One register per principal component of the covariance (Guseynov et al. 2026 for the same problem as a differential equation)
     - Payoffs with a kink need more qubits per asset
   * - ``DerivativePortfolioRisk``
     - Quantum signal processing on the pricing amplitude (Stamatopoulos et al. 2024)
     - With a loose ``epsilon``, VaR can be one scenario off; the pricing circuit is simulated by its amplitude
   * - ``load_prices``, ``load_transactions``
     - Prices and transactions from CSV files, transactions also from ARFF files; nothing is downloaded
     - Check the terms of use of your data

.. figure:: ../../examples/finance_advanced_workflow.png
   :class: workflow
   :alt: Workflow of the volatility models, several assets, derivative risk and real data

   The `example notebook <https://github.com/ChuongQuoc1413017/Qsun/blob/main/examples/Quantum_Finance_Advanced_Qsun.ipynb>`__ also tests the models on real data.

On real monthly prices (1990–2022), the quantum reservoir is close to the classical HAR model, and the historical mean beats both for the S&P 500.

On 284,807 real credit-card transactions (`OpenML 1597 <https://www.openml.org/d/1597>`__), trained on 500 normal transactions of day 1 and tested on all of day 2, average precision over 5 training samples:

.. list-table::
   :header-rows: 1

   * - Model
     - 4 features
     - 8 features
     - 29 features
   * - Quantum kernel
     - 0.093 ± 0.024
     - 0.079 ± 0.005
     - 0.046 ± 0.011
   * - Gaussian kernel
     - 0.113 ± 0.038
     - 0.068 ± 0.014
     - 0.126 ± 0.031
   * - Isolation forest
     - 0.084 ± 0.034
     - 0.070 ± 0.020
     - 0.091 ± 0.011
   * - Mahalanobis distance
     - 0.075 ± 0.022
     - 0.061 ± 0.018
     - 0.640 ± 0.231

A random guess gives 0.0014. The quantum kernel is not better than the classical methods. The data are not included: ``examples/fraud_study.py`` repeats the study.

Notes
-----

- **Distribution loading.** The pricing classes load the distribution exactly, as amplitudes. ``Qstate_preparation`` builds the same states from RY and CNOT gates. The exact loader needs O(2ⁿ) gates. Efficient loaders exist for log-concave densities, trained circuits (qGAN) and matrix-product states.
- **Linear payoff rotation.** ``european_call_circuit`` uses O(n) rotations instead of O(2ⁿ). Its bias falls like c², but an error δ in P(1) becomes an error of span·δ/c on the price. A small c therefore needs a small ε.
- **Iterative AE.** ``oracle_calls`` counts every Grover application over all shots. For the same precision, IAE needs about as many calls as QPE-based estimation, but its circuits are shallower and it uses no counting qubits.
- **Grid errors.** The quantum algorithms estimate the value on the discretized grid. That value approaches Black–Scholes as the grid gets finer and wider (``n_qubits``, ``n_std``).
- **VaR far in the tail.** Neighbouring loss levels can have CDF values closer together than the precision of amplitude estimation, so VaR can come out one grid level away from the exact value.

References
----------

- N. Stamatopoulos and W. J. Zeng, Quantum 8, 1322 (2024); N. Guseynov et al., arXiv:2511.04942 (2025); S. Jin, N. Liu, Y. Yu, Phys. Rev. Lett. 133, 230602 (2024).
- N. Stamatopoulos et al., Quantum 4, 291 (2020); J. F. Doriguello et al., TQC 2022, LIPIcs 232, 2; N. Stamatopoulos et al., Quantum 6, 770 (2022).
- V. Skarlatos and N. Konofaos, arXiv:2510.04736 (2025); G. Agliardi et al., arXiv:2508.13557 (2025).
- E. Y. Zhu et al., Phys. Rev. Research 4, 043092 (2022); O. Kyriienko and E. B. Magnusson, arXiv:2208.01203 (2022); Q. Li et al., Phys. Rev. Research 8, 023028 (2026).
- S. L. Heston, Rev. Financ. Stud. 6, 327 (1993); D. Herman et al., `arXiv:2602.03725 <https://arxiv.org/abs/2602.03725>`__ (2026); N. Guseynov et al., `arXiv:2605.26610 <https://arxiv.org/abs/2605.26610>`__ (2026).
- N. Stamatopoulos et al., `arXiv:2404.10088 <https://arxiv.org/abs/2404.10088>`__ (2024).
