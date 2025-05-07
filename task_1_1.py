#Task 1.1
# Gradient Tracking on Different Topologies

from utils import create_graph, quadratic_cost_fcn, gradient_tracking
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

np.random.seed(0)

# Parameters
NN = 10
d = 2
maxIters = 750
alpha = 0.01

# Local cost_function
Q = np.random.uniform(size=(NN, d))
r = np.random.normal(size=(NN, d))

Quad_cost_fcns = [quadratic_cost_fcn(Q[i], r[i]) for i in range(NN)]

# Find the optimal solution for performance comparison
Qcentr = np.sum(Q, axis=0)
rcentr = np.sum(r, axis=0)
z_opt = -rcentr / Qcentr
cost_opt = np.sum(quadratic_cost_fcn(Qcentr, rcentr)(z_opt)[0])

# Create graphs and run Gradient Tracking for each topology
graph_types = ['erdos', 'cycle', 'path', 'star']
results_cost = {}
results_consensus = {}

for topology in graph_types:
    print(f"Running Gradient Tracking on {topology} graph...")

    z = np.zeros((maxIters, NN, d))
    cost_distributed = np.zeros(maxIters)

    Adj, A = create_graph(NN, topology)

    cost_distributed, z = gradient_tracking(A, z, Quad_cost_fcns, alpha, maxIters)

    results_cost[topology] = np.abs(cost_distributed - cost_opt)
    z_avg = np.mean(z, axis=1)
    consensus_error = np.linalg.norm(z - z_avg[:, None, :], axis=2)
    results_consensus[topology] = consensus_error
    print((z_opt-z_avg)/z_opt)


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
