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

def cost_fcn(zz, QQ, rr):
    val = 0.5 * np.sum(QQ * zz**2, axis=-1) + np.sum(rr * zz, axis=-1)
    grad = QQ * zz + rr
    return val, grad

def gradient_tracking(A, z, s, Q, r, alpha, NN, maxIters, cost_distributed, results_cost, results_consensus, topology):
    
    for i in range(NN):
        _, s[0, i] = cost_fcn(z[0, i], Q[i], r[i])

    for k in range(maxIters - 1):
        z[k + 1] = A @ z[k] - alpha * s[k]
        s[k + 1] = A @ s[k]
        for i in range(NN):
            _, grad_new = cost_fcn(z[k + 1, i], Q[i], r[i])
            _, grad_old = cost_fcn(z[k, i], Q[i], r[i])
            s[k + 1, i] += grad_new - grad_old
            cost_distributed[k] += cost_fcn(z[k, i], Q[i], r[i])[0]

    cost_distributed[-1] = np.sum([cost_fcn(z[-1, i], Q[i], r[i])[0] for i in range(NN)])
    results_cost[topology] = np.abs(cost_distributed - cost_opt)
    z_avg = np.mean(z, axis=1)
    consensus_error = np.linalg.norm(z - z_avg[:, None, :], axis=2)
    results_consensus[topology] = consensus_error

    return results_cost, results_consensus