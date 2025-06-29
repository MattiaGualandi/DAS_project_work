#  Task 1.2– Cooperative multi-robot target localization
import numpy as np
np.random.seed(0)
from utils import compute_distances, make_localization_cost, build_custom_graph, run_gradient_tracking, plot_all_losses_and_gradients, animate_localization

# === Problem Setup ===
# Set simulation parameters for distributed localization
num_agents = 20
num_targets = 3
state_dim = 2
convergence_tol = 1e-7
max_iterations = 20000
step_size = 0.005

# Generate random agent and target positions
agent_positions = np.random.uniform(size=(num_agents, state_dim))
target_positions = np.random.uniform(size=(num_targets, state_dim))

# Set noise parameters for distance measurements
noise_mean = 0
noise_std = 0.01

# Compute noisy and true distance matrices for all agent-target pairs
noisy_distances, true_distances = compute_distances(agent_positions, target_positions, noise_mean, noise_std)

# Create the distributed localization cost function (agent-wise)
cost_fns = make_localization_cost(noisy_distances, agent_positions)

# Compute centralized optimal solution for comparison
cost_opt = np.sum(make_localization_cost(true_distances, agent_positions)(target_positions.reshape(1, num_targets, state_dim))[0])

graph_types = ['erdos', 'cycle', 'path', 'star']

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

# Overwrite graph_types to ensure it matches the results
graph_types = list(results_cost.keys())

# === Plot Results for Each Topology ===
plot_all_losses_and_gradients(results_cost, results_gradient, graph_types, cost_opt, plot_type=2)

for graph_type in graph_types:
    # Animate the evolution of the agents' state estimates
    animate_localization(agent_positions, target_positions, results_z[graph_type], graph_type)