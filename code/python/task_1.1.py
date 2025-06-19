# Task 1.1 - Gradient Tracking on Different Topologies
from utils import build_custom_graph, make_quadratic_cost, run_gradient_tracking
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(0)

# === Problem Setup ===
# Set simulation parameters for distributed quadratic optimization
num_agents = 15
state_dim = 2
convergence_tol = 1e-7
max_iterations = 5000
step_size = 0.01

# Generate random quadratic cost parameters for each agent
Q_matrices = np.zeros((num_agents, state_dim, state_dim))
for idx in range(num_agents):
    rand_mat = np.random.uniform(size=(state_dim, state_dim))
    Q_matrices[idx] = rand_mat.T @ rand_mat
r_vectors = np.random.normal(0, 1, size=(num_agents, state_dim))

# Create the distributed quadratic cost function (agent-wise)
cost_fns = [make_quadratic_cost(Q_matrices[i], r_vectors[i]) for i in range(num_agents)]

# Compute centralized optimal solution for comparison
Q_central = np.sum(Q_matrices, axis=0)
r_central = np.sum(r_vectors, axis=0)
z_opt = -np.linalg.solve(Q_central, r_central)
cost_opt = make_quadratic_cost(Q_central, r_central)(z_opt)[0]

graph_types = ['small_world']
#graph_types = ['small_world', 'complete', 'barabasi', 'random_regular']
results_cost = {}
results_consensus_error = {}
results_gradient = {}
results_z = {}

# === Run Distributed Gradient Tracking for Each Graph Topology ===
for graph_type in graph_types:
    print(f"Running Gradient Tracking on {graph_type} graph...")
    # Initialize agent state trajectories
    z_traj = np.zeros((max_iterations, num_agents, state_dim))
    z_traj[0] = np.random.rand(num_agents, state_dim)
    # Build the network graph and get the weight matrix
    _, weight_matrix = build_custom_graph(num_agents, graph_type)
    # Run the distributed gradient tracking algorithm
    cost_hist, grad_hist, z_traj = run_gradient_tracking(weight_matrix, z_traj, cost_fns, step_size, convergence_tol, max_iterations)
    # Store results for analysis
    results_cost[graph_type] = cost_hist
    results_gradient[graph_type] = grad_hist
    z_avg = np.mean(z_traj, axis=1)
    results_consensus_error[graph_type] = np.linalg.norm(z_traj - z_avg[:, None, :], axis=2)
    results_z[graph_type] = z_traj

# === Plot Results for Each Topology ===
for graph_type in graph_types:
    print(f"Plotting results for {graph_type} topology...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Results for {graph_type} Topology", fontsize=16, color='#2a3f5f')
    # Plot the evolution of the cost difference
    axes[0, 0].semilogy(results_cost[graph_type] - cost_opt, label="Distributed Cost", color='#1f77b4', linewidth=2)
    axes[0, 0].set_title("Cost Difference Evolution", color='#1f77b4')
    axes[0, 0].set_xlabel("Iterations")
    axes[0, 0].set_ylabel("Cost difference (log scale)")
    axes[0, 0].legend()
    axes[0, 0].grid(True, linestyle='--', alpha=0.6)
    # Plot the evolution of the gradient norm
    axes[0, 1].semilogy(results_gradient[graph_type], label="Gradient Norm", color='#ff7f0e', linewidth=2)
    axes[0, 1].set_title("Gradient Norm Evolution", color='#ff7f0e')
    axes[0, 1].set_xlabel("Iterations")
    axes[0, 1].set_ylabel("Gradient Norm (log scale)")
    axes[0, 1].legend()
    axes[0, 1].grid(True, linestyle='--', alpha=0.6)
    # Plot the evolution of z for each component and agent
    colors = plt.cm.viridis(np.linspace(0, 1, num_agents))
    for comp in range(state_dim):
        for agent in range(num_agents):
            axes[1, 0].plot(results_z[graph_type][:, agent, comp], label=f"Agent {agent}, Comp {comp}" if agent == 0 else "", color=colors[agent], alpha=0.7)
        axes[1, 0].axhline(y=z_opt[comp], color='r', linestyle='--', label=f"z_opt[{comp}]" if agent == num_agents - 1 else "")
    axes[1, 0].set_title("Evolution of z Components", color='#2ca02c')
    axes[1, 0].set_xlabel("Iterations")
    axes[1, 0].set_ylabel("z Value")
    axes[1, 0].legend(loc='upper right', fontsize='small', ncol=2)
    axes[1, 0].grid(True, linestyle='--', alpha=0.6)
    # Plot the consensus error for each agent
    for agent in range(num_agents):
        axes[1, 1].semilogy(results_consensus_error[graph_type][:, agent], label=f"Agent {agent}", color=colors[agent], alpha=0.7)
    axes[1, 1].set_title("Consensus Error Evolution", color='#d62728')
    axes[1, 1].set_xlabel("Iterations")
    axes[1, 1].set_ylabel("||z_i - z_avg||")
    axes[1, 1].legend(loc='upper right', fontsize='small', ncol=2)
    axes[1, 1].grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()