# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qapplication.Qfinance: applications of quantum algorithms in finance (one sub-package per application)
    Qoption_pricing : European (call, put, digital) and basket options with amplitude estimation; payoffs by quantum signal
                      processing, Fokker-Planck equation by Schroedingerisation, path-dependent and Bermudan options,
                      Greeks by quantum gradients                                              [Dec 22, 2026]
    Qportfolio      : Markowitz portfolio optimization with QAOA, QWOA, VQE, Grover Adaptive Search; ETF construction with
                      constraints by a sampling-based CVaR-VQA and local search                [Dec 22, 2026]
    Qrisk           : market risk: expected loss, Value at Risk and CVaR with amplitude estimation; portfolio with the
                      smallest CVaR by quantum subgradients                                    [Dec 22, 2026]
    Qcredit_risk    : credit-portfolio loss (Gaussian conditional independence model)
    Qgenerative     : dependence between assets learned by a quantum copula                    [Dec 22, 2026]
    Qfraud_detection: unsupervised fraud detection with quantum kernels                        [Dec 22, 2026]
    Qforecasting    : realized-volatility forecasts with quantum reservoir computing           [Dec 22, 2026]
    shared modules  : Qdistributions (log-normal, normal, correlated assets), Qestimation (quantum vs classical)
                      Qiterative_estimation (iterative amplitude estimation, no phase estimation)   [Dec 05, 2026]
                      Qstate_preparation (distribution loading, payoff rotations, comparator circuits) [Dec 05, 2026]
                      Qmarket_data (prices and transactions from CSV files)                    [Dec 22, 2026]
"""
from Qsun.Qapplication.Qfinance import (Qoption_pricing, Qportfolio, Qrisk, Qcredit_risk, Qgenerative,
                                         Qfraud_detection, Qforecasting)
from Qsun.Qapplication.Qfinance.Qdistributions import lognormal_distribution, normal_distribution, bivariate_lognormal
from Qsun.Qapplication.Qfinance.Qestimation import quantum_expectation, classical_expectation, estimate_objective
from Qsun.Qapplication.Qfinance.Qiterative_estimation import iterative_amplitude_estimation
from Qsun.Qapplication.Qfinance.Qstate_preparation import (uniformly_controlled_ry, rotation_tree_angles,
                                                           load_distribution, distribution_circuit, payoff_rotation,
                                                           comparator, linear_rotation, european_call_circuit,
                                                           objective_probability, good_states)
from Qsun.Qapplication.Qfinance.Qmarket_data import load_prices, load_transactions, log_returns, split_transactions
