# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Classical optimizers and gradients for variational quantum algorithms
    - parameter_shift_gradient: exact gradient for gates exp(-i*theta*P/2) (RX, RY, RZ, ...)
      dC/dtheta_k = [C(theta_k + pi/2) - C(theta_k - pi/2)] / 2
    - finite_difference_gradient: central differences, for any parameterized circuit
    - adam, gradient_descent, spsa
    Updated on Tuesday Dec 22, 2026:
    - natural_gradient: theta <- theta - lr g^-1 grad E, g = Fubini-Study metric of the state (optional momentum)
    - rotosolve: every parameter in turn is set to the exact minimum of the sinusoid E(theta_k)
    - bfgs: quasi-Newton method with a line search, for exact gradients

References: K. Mitarai et al., Phys. Rev. A 98, 032309 (2018); M. Schuld et al., Phys. Rev. A 99, 032331 (2019);
            D. P. Kingma and J. Ba, arXiv:1412.6980 (2014); J. C. Spall, IEEE Trans. Autom. Control 37, 332 (1992);
            J. Stokes et al., Quantum 4, 269 (2020) (natural gradient); O. Borysenko et al., arXiv:2409.01978 (2024)
            (momentum); M. Ostaszewski, E. Grant, M. Benedetti, Quantum 5, 391 (2021) (Rotosolve)
"""
import numpy as np

def parameter_shift_gradient(cost, theta, shift=np.pi/2):
    """exact gradient when every parameter enters one rotation gate exp(-i*theta*P/2)"""
    theta = np.asarray(theta, dtype=float)
    grad = np.zeros_like(theta)
    for k in range(len(theta)):
        e = np.zeros_like(theta)
        e[k] = shift
        grad[k] = (cost(theta + e) - cost(theta - e))/(2*np.sin(shift))
    return grad

def finite_difference_gradient(cost, theta, eps=1e-4):
    """central finite differences"""
    theta = np.asarray(theta, dtype=float)
    grad = np.zeros_like(theta)
    for k in range(len(theta)):
        e = np.zeros_like(theta)
        e[k] = eps
        grad[k] = (cost(theta + e) - cost(theta - e))/(2*eps)
    return grad

def adam(cost, theta, gradient, lr=0.05, iterations=100, beta1=0.9, beta2=0.999, eps=1e-8, callback=None):
    """minimize cost(theta) with Adam, gradient(cost, theta) returns the gradient
    return (best theta, history of the cost)"""
    theta = np.array(theta, dtype=float)
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)
    history = [cost(theta)]
    best_theta, best_cost = theta.copy(), history[0]
    for it in range(1, iterations + 1):
        g = gradient(cost, theta)
        m = beta1*m + (1 - beta1)*g
        v = beta2*v + (1 - beta2)*g**2
        theta -= lr*(m/(1 - beta1**it))/(np.sqrt(v/(1 - beta2**it)) + eps)
        history.append(cost(theta))
        if history[-1] < best_cost:
            best_theta, best_cost = theta.copy(), history[-1]
        if callback is not None:
            callback(it, theta, history[-1])
    return best_theta, history

def gradient_descent(cost, theta, gradient, lr=0.1, iterations=100, callback=None):
    """plain gradient descent, return (best theta, history of the cost)"""
    theta = np.array(theta, dtype=float)
    history = [cost(theta)]
    best_theta, best_cost = theta.copy(), history[0]
    for it in range(1, iterations + 1):
        theta -= lr*gradient(cost, theta)
        history.append(cost(theta))
        if history[-1] < best_cost:
            best_theta, best_cost = theta.copy(), history[-1]
        if callback is not None:
            callback(it, theta, history[-1])
    return best_theta, history

def spsa(cost, theta, iterations=200, a=0.2, c=0.1, alpha=0.602, gamma=0.101, seed=None, callback=None):
    """Simultaneous Perturbation Stochastic Approximation: 2 cost evaluations per iteration
    (suited to noisy costs, e.g. estimated from measurement shots)"""
    rng = np.random.default_rng(seed)
    theta = np.array(theta, dtype=float)
    history = [cost(theta)]
    best_theta, best_cost = theta.copy(), history[0]
    for it in range(1, iterations + 1):
        a_k = a/(it + 10)**alpha
        c_k = c/it**gamma
        delta = rng.choice([-1, 1], size=len(theta))
        g = (cost(theta + c_k*delta) - cost(theta - c_k*delta))/(2*c_k)*delta
        theta -= a_k*g
        history.append(cost(theta))
        if history[-1] < best_cost:
            best_theta, best_cost = theta.copy(), history[-1]
        if callback is not None:
            callback(it, theta, history[-1])
    return best_theta, history

def natural_gradient(cost, theta, gradient, metric, lr=0.1, iterations=100, momentum=0.0, regularization=1e-3):
    """quantum natural gradient; metric(theta): Fubini-Study metric (Qansatz.PauliCircuit.metric)
    momentum: fraction of the last step that is added (0: plain natural gradient); return (best theta, history)"""
    theta = np.array(theta, dtype=float)
    history = [cost(theta)]
    best_theta, best_cost, step = theta.copy(), history[0], np.zeros_like(theta)
    for it in range(iterations):
        g = metric(theta) + regularization*np.eye(len(theta))
        step = momentum*step - lr*np.linalg.solve(g, gradient(cost, theta))
        theta = theta + step
        history.append(cost(theta))
        if history[-1] < best_cost:
            best_theta, best_cost = theta.copy(), history[-1]
    return best_theta, history

def rotosolve(cost, theta, iterations=20, tol=1e-9):
    """coordinate descent for circuits where every parameter enters one rotation exp(-i theta P/2):
    E(theta_k) = a + b sin(theta_k + c) is known from 3 values; one iteration = one sweep, 2 to 3 evaluations per parameter"""
    theta = np.array(theta, dtype=float)
    history = [cost(theta)]
    for it in range(iterations):
        for k in range(len(theta)):
            values = []
            for shift in (0.0, np.pi/2, -np.pi/2):
                e = theta.copy()
                e[k] += shift
                values.append(cost(e))
            theta[k] += -np.pi/2 - np.arctan2(2*values[0] - values[1] - values[2], values[1] - values[2])
        theta = (theta + np.pi) % (2*np.pi) - np.pi
        history.append(cost(theta))
        if history[-2] - history[-1] < tol:
            break
    return theta, history

def bfgs(function, theta, iterations=200, tol=1e-8):
    """BFGS; function(theta) returns (cost, gradient); stop when the gradient is below tol; return (theta, history)"""
    theta = np.array(theta, dtype=float)
    value, g = function(theta)
    history, B, n = [value], np.eye(len(theta)), len(theta)
    for it in range(iterations):
        if n == 0 or np.abs(g).max() < tol:
            break
        d = -B @ g
        if d @ g >= 0:                                 # not a descent direction: restart from the gradient
            B, d = np.eye(n), -g
        step = min(1.0, 1.0/np.abs(d).max())           # angles: never more than 1 radian
        while True:                                    # Armijo line search
            new, g_new = function(theta + step*d)
            if new <= value + 1e-4*step*(d @ g) or step < 1e-10:
                break
            step /= 2
        if new > value:
            break
        s, y = step*d, g_new - g
        theta, change, value, g = theta + s, value - new, new, g_new
        history.append(value)
        if y @ s > 1e-14:
            rho = 1/(y @ s)
            V = np.eye(n) - rho*np.outer(s, y)
            B = V @ B @ V.T + rho*np.outer(s, s)
        if change < 1e-14 and np.abs(g).max() < 1e-5:
            break
    return theta, history
