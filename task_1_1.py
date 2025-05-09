#Task 1.1
# Gradient Tracking on Different Topologies

from utils import create_graph, quadratic_cost_fcn, gradient_tracking
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

np.random.seed(0)

# Parameters
NN = 10             # Number of agents
d = 2               # Dimension of the problem
eps = 1e-20          # Tolerance for convergence
maxIters = 750     # Maximum number of iterations
alpha = 0.05        # Step size

# Generate random cost functions parameters
# Generate random symmetric positive semi-definite matrices for Q
Q = np.zeros((NN, d, d))
for i in range(NN):
    QA = np.random.uniform(size=(d, d))           # Random matrix
    Q[i] = QA.T @ QA                              # Ensure positive semi-definite
    r = np.random.normal(0,1,size=(NN, d))        # Linear cost vector

# Create cost functions for each agent
Quad_cost_fcns = [quadratic_cost_fcn(Q[i], r[i]) for i in range(NN)]

# Find the optimal solution for performance comparison
Qcentr = np.sum(Q, axis=0)
rcentr = np.sum(r, axis=0)
z_opt = np.linalg.solve(Qcentr, -rcentr)  # Centralized optimal solution
cost_opt = np.sum(quadratic_cost_fcn(Qcentr, rcentr)(z_opt)[0])

# Create graphs and run Gradient Tracking for each topology
graph_types = ['erdos', 'cycle', 'path', 'star']
results_cost = {}
results_consensus_error = {}
results_gradient = {}
results_z = {}

for topology in graph_types:
    print(f"Running Gradient Tracking on {topology} graph...")

    z = np.zeros((maxIters, NN, d))             # Allocate z for all iterations and set initial value to zero
    cost_distributed = np.zeros(maxIters)       # Allocate cost for all iterations

    Adj, A = create_graph(NN, topology)         # Create the graph and adjacency matrix

    # Run Gradient Tracking
    cost_distributed, cost_gradient, z = gradient_tracking(A, z, Quad_cost_fcns, alpha, eps, maxIters)

    #Compute and save relevant metrics
    results_cost[topology] = cost_distributed
    results_gradient[topology] = cost_gradient
    z_avg = np.mean(z, axis=1)
    results_consensus_error[topology] = np.linalg.norm(z - z_avg[:, None, :], axis=2)
    results_z[topology] = z


# # Plotting cost and average consensus error
# fig, axes = plt.subplots(1, 2, figsize=(12, 5))


# for topo in graph_types:
#     axes[0].semilogy(results_cost[topo], label=topo)
# axes[0].set_title("Cost Convergence vs Centralized Optimum")
# axes[0].set_xlabel("Iterations")
# axes[0].set_ylabel("Cost Error")
# axes[0].legend()
# axes[0].grid(True)

# for topo in graph_types:
#     avg_consensus_error = np.mean(results_consensus[topo], axis=1)
#     axes[1].semilogy(avg_consensus_error, label=topo)
# axes[1].set_title("Average Consensus Error")
# axes[1].set_xlabel("Iterations")
# axes[1].set_ylabel("||z_i - z_avg||")
# axes[1].legend()
# axes[1].grid(True)

# plt.tight_layout()
# plt.show()

# # Plot each agent's consensus error for each graph type
# for topo in graph_types:
#     fig, ax = plt.subplots(figsize=(10, 5))
#     for i in range(NN):
#         ax.semilogy(results_consensus[topo][:, i], label=f"Agent {i}")
#     ax.set_title(f"Consensus Error per Agent ({topo} graph)")
#     ax.set_xlabel("Iterations")
#     ax.set_ylabel("||z_i - z_avg||")
#     ax.grid(True)
#     ax.legend()
#     plt.tight_layout()
#     plt.show()

# Plotting for each topology
for topo in graph_types:
    print(f"Plotting results for {topo} topology...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Results for {topo} Topology", fontsize=16)

    # Plot the evolution of the cost
    axes[0, 0].plot(results_cost[topo], label="Distributed Cost")
    axes[0, 0].axhline(y=cost_opt, color='r', linestyle='--', label="Centralized Optimal Cost")
    axes[0, 0].set_title("Cost Evolution")
    axes[0, 0].set_xlabel("Iterations")
    axes[0, 0].set_ylabel("Cost (log scale)")
    axes[0, 0].legend()
    axes[0, 0].grid(True)

    # Plot the evolution of the gradient norm
    axes[0, 1].semilogy(results_gradient[topo], label="Gradient Norm")
    axes[0, 1].set_title("Gradient Norm Evolution")
    axes[0, 1].set_xlabel("Iterations")
    axes[0, 1].set_ylabel("Gradient Norm (log scale)")
    axes[0, 1].legend()
    axes[0, 1].grid(True)

    # Plot the evolution of z for each component
    for component in range(d):  # Iterate over each dimension of z
        for i in range(NN):  # Iterate over each agent
            axes[1, 0].plot(results_z[topo][:, i, component], label=f"Agent {i}, Component {component}" if i == 0 else "")
        axes[1, 0].axhline(y=z_opt[component], color='r', linestyle='--', label=f"z_opt[{component}]" if i == NN - 1 else "")
    axes[1, 0].set_title("Evolution of z Components")
    axes[1, 0].set_xlabel("Iterations")
    axes[1, 0].set_ylabel("z Value")
    axes[1, 0].legend()
    axes[1, 0].grid(True)

    # Plot the consensus error
    for i in range(NN):
        axes[1, 1].semilogy(results_consensus_error[topo][:, i], label=f"Agent {i}")
    axes[1, 1].set_title("Consensus Error Evolution")
    axes[1, 1].set_xlabel("Iterations")
    axes[1, 1].set_ylabel("||z_i - z_avg||")
    axes[1, 1].legend()
    axes[1, 1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to fit the title
    plt.show()