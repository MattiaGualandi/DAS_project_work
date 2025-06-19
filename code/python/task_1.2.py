import numpy as np
import matplotlib.pyplot as plt
from utils import build_custom_graph, run_gradient_tracking, make_localization_cost, animate_localization, compute_noisy_distances

np.random.seed(0)

# === Problem Setup ===
# Set simulation parameters for distributed localization
num_agents = 20
num_targets = 3
state_dim = 2
convergence_tol = 1e-20
max_iterations = 5000
step_size = 0.01

# Generate random agent and target positions
agent_positions = np.random.uniform(size=(num_agents, state_dim))
target_positions = np.random.uniform(size=(num_targets, state_dim))

# Set noise parameters for distance measurements
noise_mean = 0
noise_std = 0.01

# Compute noisy and true distance matrices for all agent-target pairs
noisy_distances, true_distances = compute_noisy_distances(agent_positions, target_positions, noise_mean, noise_std)

# Create the distributed localization cost function (agent-wise)
cost_fns = [make_localization_cost(noisy_distances[i], agent_positions[i]) for i in range(num_agents)]

# Compute centralized optimal solution for comparison
z_opt = np.tile(target_positions, (num_agents, 1, 1))
cost_opt = 0.0
for i in range(num_agents):
    cost_opt += cost_fns[i](z_opt[i])[0]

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
    z_traj = np.zeros((max_iterations, num_agents, num_targets * state_dim))
    z_traj[0] = np.random.rand(num_agents, num_targets * state_dim)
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
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Results for {graph_type} Topology", fontsize=16, color='#2a3f5f')
    # Plot the evolution of the cost
    axes[0].semilogy(abs(results_cost[graph_type]), label="Distributed Cost", color='#1f77b4', linewidth=2)
    axes[0].axhline(y=cost_opt, color='r', linestyle='--', label="Centralized Optimal Cost")
    axes[0].set_title("Cost Evolution", color='#1f77b4')
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Cost (log scale)")
    axes[0].legend()
    axes[0].grid(True, linestyle='--', alpha=0.6)
    # Plot the evolution of the gradient norm
    axes[1].semilogy(results_gradient[graph_type], label="Gradient Norm", color='#ff7f0e', linewidth=2)
    axes[1].set_title("Gradient Norm Evolution", color='#ff7f0e')
    axes[1].set_xlabel("Iterations")
    axes[1].set_ylabel("Gradient Norm (log scale)")
    axes[1].legend()
    axes[1].grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.show()
    # Animate the evolution of the agents' state estimates
    animate_localization(agent_positions, target_positions, results_z[graph_type], graph_type)