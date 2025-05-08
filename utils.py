# Functions Task 1

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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

def localization_cost_fcn(d_i_T, p_i):
    def cost_fcn(zz):
        d = p_i.shape[0]
        TT = d_i_T.shape[0]
        zz = zz.reshape(TT, d)
        TT = d_i_T.shape[0]
        cost_i = 0.0
        grad_i = np.zeros_like(zz)

        for j in range(TT):
            #print(d_i_T.shape, p_i.shape, zz.shape)
            residual = d_i_T[j]**2 - np.linalg.norm(zz[j] - p_i)**2
            cost_i += residual**2
            grad_i[j] = -4 * residual * (zz[j] - p_i)
        grad_i = grad_i.flatten()
        return cost_i, grad_i
    return cost_fcn

def gradient_tracking(A, z, cost_fcn, alpha, maxIters):
    NN = A.shape[0]

    cost_distributed = np.zeros(maxIters)
    s = np.zeros_like(z)
    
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

def simulate_localization(positions, targets, estimates):
    iterations, N, _ = estimates.shape
    T, d = targets.shape
    estimates_unpacked = estimates.reshape((iterations, N, T, d))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Plot fixed positions
    agents_plot, = ax.plot(positions[:, 0], positions[:, 1], 'ro', label='Robots')
    targets_plot, = ax.plot(targets[:, 0], targets[:, 1], 'ks', label='True Targets')

    # Create one scatter plot per target estimate
    estimate_scatter = [ax.plot([], [], 'bo', alpha=0.5, label=f'Est. Target {i+1}')[0] for i in range(T)]

    def update(frame):
        for t in range(T):
            estimates_t = estimates_unpacked[frame, :, t, :]  # (N, 2)
            estimate_scatter[t].set_data(estimates_t[:, 0], estimates_t[:, 1])
        ax.set_title(f"Iteration {frame}")
        return estimate_scatter

    ani = FuncAnimation(fig, update, frames=range(0, iterations, 5), interval=10, blit=False)
    ax.legend()
    plt.grid(True)
    plt.show()