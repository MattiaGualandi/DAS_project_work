# Functions Task 1

import numpy as np
import networkx as nx

def create_graph(NN, topology="erdos", p_er=0.5):
    if topology == "erdos":
        while True:
            G = nx.erdos_renyi_graph(NN, p_er)
            if nx.is_connected(G):
                break
    elif topology == "cycle":
        G = nx.cycle_graph(NN)
    elif topology == "path":
        G = nx.path_graph(NN)
    elif topology == "star":
        G = nx.star_graph(NN - 1)
    else:
        raise ValueError("Unknown topology type")

    Adj = nx.adjacency_matrix(G).toarray()

    # Metropolis-Hastings weights
    W = np.zeros((NN, NN))
    for i in range(NN):
        for j in range(NN):
            if Adj[i, j] == 1:
                W[i, j] = 1 / (1 + max(np.sum(Adj[i]), np.sum(Adj[j])))
        W[i, i] = 1 - np.sum(W[i])

    return Adj, W

def quadratic_cost_fcn(QQ, rr):
    def cost_fcn(zz):
        val = 0.5 * np.sum(QQ * zz**2, axis=-1) + np.sum(rr * zz, axis=-1)
        grad = np.array(QQ * zz + rr)
        return val, grad
    return cost_fcn

def gradient_tracking(A, z, cost_fcn, alpha, maxIters):
    
    NN = A.shape[0]
    cost_distributed = np.zeros(maxIters)
    s = np.zeros((maxIters, NN, z.shape[2]))

    for i in range(NN):
        _, s[0, i] = cost_fcn[i](z[0, i])

    for k in range(maxIters - 1):
        z[k + 1] = A @ z[k] - alpha * s[k]
        s[k + 1] = A @ s[k]
        for i in range(NN):
            _, grad_new = cost_fcn[i](z[k + 1, i])
            _, grad_old = cost_fcn[i](z[k, i])
            s[k + 1, i] += grad_new - grad_old
            cost_distributed[k] += cost_fcn[i](z[k, i])[0]

    cost_distributed[-1] = np.sum([cost_fcn[i](z[-1, i])[0] for i in range(NN)])

    return cost_distributed, z