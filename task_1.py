import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

np.random.seed(0)

def create_graph(NN, p_er):
    ONES = np.ones((NN, NN))
    while 1:
        G = nx.erdos_renyi_graph(NN, p_er)
        Adj = nx.adjacency_matrix(G).toarray()
        test = np.linalg.matrix_power(Adj + np.eye(NN), NN)
        if np.all(test > 0):
            break
    A = Adj + np.eye(NN)
    while any(abs(np.sum(A, axis=1) - 1) > 1e-10):
        A = A / (A @ ONES)
        A = A / (ONES.T @ A)
        A = np.abs(A)
    return Adj, A

def cost_fcn(zz, QQ, rr):
    val = 0.5 * np.sum(QQ * zz**2, axis=-1) + np.sum(rr * zz, axis=-1)
    grad = QQ * zz + rr
    return val, grad

# Parameters
NN = 10          # number of agents
d = 5            # dimension of z
maxIters = 200
alpha = 0.01

# Local cost function parameters
Q = np.random.uniform(size=(NN, d))
r = np.random.normal(size=(NN, d))

Qcentr = np.sum(Q, axis=0)
rcentr = np.sum(r, axis=0)
z_opt = -rcentr / Qcentr
cost_opt, _ = cost_fcn(z_opt, Qcentr, rcentr)

# Initialization
z = np.zeros((maxIters, NN, d))
s = np.zeros((maxIters, NN, d))
cost = np.zeros(maxIters)

for i in range(NN):
    _, s[0, i] = cost_fcn(z[0, i], Q[i], r[i])

Adj, A = create_graph(NN, 0.5)

# Gradient Tracking Iterations
for k in range(maxIters - 1):
    z[k + 1] = A @ z[k] - alpha * s[k]
    s[k + 1] = A @ s[k]
    for i in range(NN):
        _, grad_new = cost_fcn(z[k + 1, i], Q[i], r[i])
        _, grad_old = cost_fcn(z[k, i], Q[i], r[i])
        s[k + 1, i] += grad_new - grad_old
        cost[k] += cost_fcn(z[k, i], Q[i], r[i])[0]

# Cost function plot (centralized convergence)
fig, axes = plt.subplots(figsize=(10, 5), nrows=1, ncols=2)

axes[0].semilogy(np.abs(cost[:-1] - np.sum(cost_opt)), label='Cost error')
axes[0].set_title("Centralized Cost Convergence")
axes[0].set_xlabel("Iterations")
axes[0].set_ylabel("|Cost - Cost*|")
axes[0].grid(True)
axes[0].legend()

# Consensus error plot
z_avg = np.mean(z, axis=1)
consensus_error = np.linalg.norm(z - z_avg[:, None, :], axis=2)

for i in range(NN):
    axes[1].semilogy(consensus_error[:, i], label=f"Agent {i}")
axes[1].set_title("Consensus Error")
axes[1].set_xlabel("Iterations")
axes[1].set_ylabel("||z_i - z_avg||")
axes[1].grid(True)

plt.tight_layout()
plt.show()

from scipy.optimize import minimize

# Centralized reference
z_opt = -np.sum(r, axis=0) / np.sum(Q, axis=0)  # same as before
cost_opt = np.sum(cost_fcn(z_opt, Q, r)[0])     # total centralized cost

# Recompute distributed cost per iteration and centralized cost per iteration
cost_distributed = np.zeros(maxIters)
for k in range(maxIters):
    for i in range(NN):
        cost_distributed[k] += cost_fcn(z[k, i], Q[i], r[i])[0]

# Plotting
fig, axes = plt.subplots(figsize=(10, 5), nrows=1, ncols=2)

# Plot cost error wrt centralized solution
axes[0].semilogy(np.abs(cost_distributed - cost_opt), label='|Distributed Cost - Centralized Cost|')
axes[0].set_title("Cost Convergence vs Centralized Optimum")
axes[0].set_xlabel("Iterations")
axes[0].set_ylabel("Error")
axes[0].legend()
axes[0].grid(True)

# Consensus error
z_avg = np.mean(z, axis=1)
consensus_error = np.linalg.norm(z - z_avg[:, None, :], axis=2)

for i in range(NN):
    axes[1].semilogy(consensus_error[:, i], label=f"Agent {i}")
axes[1].set_title("Consensus Error")
axes[1].set_xlabel("Iterations")
axes[1].set_ylabel("||z_i - z_avg||")
axes[1].grid(True)

plt.tight_layout()
plt.show()
