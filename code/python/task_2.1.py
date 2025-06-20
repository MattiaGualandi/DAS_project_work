import numpy as np
import matplotlib.pyplot as plt
from utils import build_custom_graph, make_aggregative_cost, run_aggregative_tracking, phi, make_circle_points, animate_aggregative, plot_all_losses_and_gradients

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
cost_fns = make_aggregative_cost(target_positions, 0.5)

# Define the types of graphs to simulate
# Each graph type represents a different network topology for agent communication
graph_types = ['erdos', 'cycle', 'path', 'star']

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
    cost_hist = np.zeros(max_iterations)                                 # Allocate cost history for all iterations
    grad_hist = np.zeros(max_iterations)                                 # Allocate gradient history for all iterations
    
    # Build the network graph and get the weight matrix
    _, weight_matrix = build_custom_graph(num_agents, graph_type)
    
    # Execute the aggregative tracking algorithm
    cost_hist, grad_hist, z_traj, s_traj = run_aggregative_tracking(weight_matrix, z_traj, cost_fns, phi , step_size, convergence_tol, max_iterations)
    
    # Store the results for analysis
    results_cost[graph_type] = cost_hist
    results_gradient[graph_type] = grad_hist
    results_z[graph_type] = z_traj
    results_s[graph_type] = s_traj

# === Plot Results for Each Topology ===
print(f"Plotting results for {graph_type} topology")
plot_all_losses_and_gradients(results_cost, results_gradient, graph_types)  
    
# Animate the evolution of the agents' states
for graph_type in graph_types:
    animate_aggregative(results_z[graph_type], target_positions, results_s[graph_type], graph_type)