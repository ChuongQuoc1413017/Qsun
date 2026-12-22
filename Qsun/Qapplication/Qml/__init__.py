# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Qsun.Qapplication.Qml: quantum machine learning algorithms built on Qsun
    Qkernel_methods : quantum (fidelity) kernel, kernel-target alignment, quantum kernel ridge regression
    Qsvm            : QSVC, quantum support vector classifier (SMO or least-squares SVM)
    Qnn             : QNN, variational quantum neural network (classification / regression, parameter shift)
    Qpca            : QPCA, quantum principal component analysis (phase estimation on the density matrix)
    Qreservoir      : QuantumReservoir, quantum reservoir computing / extreme learning machine
    Updated on Tuesday Dec 22, 2026
    Qprojected_kernel : projected quantum kernel, geometric difference to a classical kernel, TrainableKernel
    Qconvolutional    : QCNN (classification of quantum states), cluster-Ising ground states
    Qgraph_network    : QuantumGraphClassifier, permutation-equivariant network for graphs
    Qgenerative       : IQPGenerativeModel (trained classically, sampled on a quantum computer), MMD
"""
from Qsun.Qapplication.Qml.Qkernel_methods import (feature_states, quantum_kernel_matrix, center_kernel,
                                                   kernel_target_alignment, QuantumKernelRidge)
from Qsun.Qapplication.Qml.Qsvm import QSVC, smo
from Qsun.Qapplication.Qml.Qnn import QNN
from Qsun.Qapplication.Qml.Qpca import QPCA, density_matrix
from Qsun.Qapplication.Qml.Qreservoir import QuantumReservoir
from Qsun.Qapplication.Qml.Qprojected_kernel import TrainableKernel, geometric_difference, projected_quantum_kernel
from Qsun.Qapplication.Qml.Qconvolutional import QCNN, cluster_ising_hamiltonian, cluster_ising_states
from Qsun.Qapplication.Qml.Qgraph_network import QuantumGraphClassifier, graph_circuit
from Qsun.Qapplication.Qml.Qgenerative import IQPGenerativeModel, mmd_squared
