# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qapplication.Qfinance.Qoption_pricing: option pricing with quantum amplitude estimation
    Qeuropean : EuropeanOption (call, put, digital), black_scholes, payoff
    Qbasket   : BasketOption (two correlated assets)
    Updated on Tuesday Dec 22, 2026
    Qsignal_payoff     : QSPOption (payoff encoded by quantum signal processing, no arithmetic)
    Qschrodingerisation: SchrodingerisedOption (Fokker-Planck equation as a Hamiltonian simulation, local volatility)
    Qpath_dependent    : PathOption (Asian, lookback, barrier), BermudanOption (quantum least squares Monte Carlo)
    Qheston            : HestonOption (stochastic volatility), heston_price, implied_volatility
    Qmulti_asset       : MultiAssetOption (basket, best-of, worst-of, exchange on several correlated assets)
    Qgreeks            : quantum_greeks, quantum_gradient (all the sensitivities from one measurement)
"""
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qeuropean import EuropeanOption, black_scholes, payoff
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qbasket import BasketOption
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qsignal_payoff import QSPOption, payoff_polynomial
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qschrodingerisation import SchrodingerisedOption
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qpath_dependent import BermudanOption, PathOption, gauss_hermite, price_paths
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qgreeks import black_scholes_greeks, quantum_gradient, quantum_greeks
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qheston import HestonOption, heston_price, implied_volatility
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qmulti_asset import MultiAssetOption
