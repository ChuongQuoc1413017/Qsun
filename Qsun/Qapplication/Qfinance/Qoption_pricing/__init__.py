# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qapplication.Qfinance.Qoption_pricing: option pricing with quantum amplitude estimation
    Qeuropean : EuropeanOption (call, put, digital), black_scholes, payoff
    Qbasket   : BasketOption (two correlated assets)
"""
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qeuropean import EuropeanOption, black_scholes, payoff
from Qsun.Qapplication.Qfinance.Qoption_pricing.Qbasket import BasketOption
