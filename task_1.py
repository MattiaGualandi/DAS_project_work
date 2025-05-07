
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

np.random.seed(0)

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

def gradient_tracking(A, z, s, Q, r, alpha):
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

# Parameters
NN = 10
d = 2
maxIters = 500
alpha = 0.01

# Local cost parameters
Q = np.random.uniform(size=(NN, d))
r = np.random.normal(size=(NN, d))

Qcentr = np.sum(Q, axis=0)
rcentr = np.sum(r, axis=0)
z_opt = -rcentr / Qcentr
cost_opt = np.sum(cost_fcn(z_opt, Q, r)[0])

graph_types = ['erdos', 'cycle', 'path', 'star']
results_cost = {}
results_consensus = {}

for topology in graph_types:
    print(f"Running Gradient Tracking on {topology} graph...")

    z = np.zeros((maxIters, NN, d))
    s = np.zeros((maxIters, NN, d))
    cost_distributed = np.zeros(maxIters)

    Adj, A = create_graph(NN, topology)

    results_cost, results_consensus = gradient_tracking(A, z, s, Q, r, alpha)

# Plotting cost and average consensus error
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for topo in graph_types:
    axes[0].semilogy(results_cost[topo], label=topo)
axes[0].set_title("Cost Convergence vs Centralized Optimum")
axes[0].set_xlabel("Iterations")
axes[0].set_ylabel("Cost Error")
axes[0].legend()
axes[0].grid(True)

for topo in graph_types:
    avg_consensus_error = np.mean(results_consensus[topo], axis=1)
    axes[1].semilogy(avg_consensus_error, label=topo)
axes[1].set_title("Average Consensus Error")
axes[1].set_xlabel("Iterations")
axes[1].set_ylabel("||z_i - z_avg||")
axes[1].legend()
axes[1].grid(True)

plt.tight_layout()
plt.show()

# Plot each agent's consensus error for each graph type
for topo in graph_types:
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(NN):
        ax.semilogy(results_consensus[topo][:, i], label=f"Agent {i}")
    ax.set_title(f"Consensus Error per Agent ({topo} graph)")
    ax.set_xlabel("Iterations")
    ax.set_ylabel("||z_i - z_avg||")
    ax.grid(True)
    ax.legend()
    plt.tight_layout()
    plt.show()
