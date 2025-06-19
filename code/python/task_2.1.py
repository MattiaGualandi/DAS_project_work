import numpy as np
import matplotlib.pyplot as plt
from utils import build_custom_graph, make_aggregative_cost, run_aggregative_tracking, make_identity_phi, make_circle_points, animate_aggregative

np.random.seed(0)

# === Problem Setup ===
# Set simulation parameters for distributed aggregative optimization
num_agents = 20
state_dim = 2
convergence_tol = 1e-7
max_iterations = 6000
step_size = 0.003

# Generate target positions in a noisy circular formation
# Each target is placed near the circumference of a circle with random perturbation
# This simulates a more realistic, non-perfect circular distribution
target_positions = make_circle_points(center_pt=(0, 0), rad=1, num_pts=num_agents)

# Create aggregative cost function for each agent
cost_fns = [make_aggregative_cost(target_positions[i], 0.5) for i in range(num_agents)]
phi_fns = [make_identity_phi() for _ in range(num_agents)]

# Define the types of graphs to simulate
# Each graph type represents a different network topology for agent communication
graph_types = ['small_world']
#graph_types = ['small_world', 'complete', 'barabasi', 'random_regular']
results_cost = {}
results_gradient = {}
results_z = {}
results_s = {}

# === Run Aggregative Tracking for Each Graph Topology ===
for graph_type in graph_types:
    print(f"Running Aggregative Tracking on {graph_type} graph...")
    
    # Initialize agent state trajectories
    z_traj = np.zeros((max_iterations, num_agents, state_dim))          # Trajectory of z values for all agents
    z_traj[0] = np.random.rand(num_agents, state_dim)                   # Random initialization of z
    
    # Build the network graph and get the weight matrix
    _, weight_matrix = build_custom_graph(num_agents, graph_type)
    
    # Execute the aggregative tracking algorithm
    cost_hist, grad_hist, z_traj, s_traj = run_aggregative_tracking(weight_matrix, z_traj, cost_fns, phi_fns, step_size, convergence_tol, max_iterations)
    
    # Store the results for analysis
    results_cost[graph_type] = cost_hist
    results_gradient[graph_type] = grad_hist
    results_z[graph_type] = z_traj
    results_s[graph_type] = s_traj

# === Plot Results for Each Topology ===
for graph_type in graph_types:
    print(f"Plotting results for {graph_type} topology...")
    
    # Create subplots for cost and gradient norm evolution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Results for {graph_type} Topology", fontsize=16, color='#2a3f5f')
    
    # Plot the evolution of the cost
    axes[0].semilogy(results_cost[graph_type], label="Distributed Cost", color='#1f77b4', linewidth=2)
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
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to fit the title
    plt.show()
    
    # Animate the evolution of the agents' states
    animate_aggregative(results_z[graph_type], target_positions, results_s[graph_type], graph_type)