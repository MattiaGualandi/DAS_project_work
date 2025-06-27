# Task 2.1– Distributed aggregative optimization
import numpy as np
np.random.seed(0)
from utils import make_target_points, make_aggregative_cost, build_custom_graph, run_aggregative_tracking, plot_all_losses_and_gradients, animate_aggregative

# === Problem Setup ===
# Set simulation parameters for distributed aggregative optimization
num_agents = 20
state_dim = 2
convergence_tol = 1e-7
max_iterations = 20000
step_size = 0.003
gamma = 0.5

# Generate target positions in a circular formation
#When random=False, the targets are placed in a circle
#When random=True, the targets are placed randomly
target_positions = make_target_points(num_agents,d=state_dim, random=False)

# Create aggregative cost function for each agent
#cost_fns = make_aggregative_cost(target_positions, gamma)

# Define the types of graphs to simulate
graph_types = ['erdos']#, 'cycle', 'path', 'star']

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
    _, weight_matrix = build_custom_graph(num_agents, graph_type, probability_erdos=1.0)

    cost_fns = make_aggregative_cost(weight_matrix, target_positions, gamma)

    
    # Execute the aggregative tracking algorithm
    cost_hist, grad_hist, z_traj, s_traj = run_aggregative_tracking(weight_matrix, z_traj, cost_fns, step_size, convergence_tol, max_iterations)
    
    # Store the results for analysis
    results_cost[graph_type] = cost_hist
    results_gradient[graph_type] = grad_hist
    results_z[graph_type] = z_traj
    results_s[graph_type] = s_traj

# === Plot Results for all Topologies ===
plot_all_losses_and_gradients(results_cost, results_gradient, graph_types)  
    
# Animate the evolution of the agents' states
for graph_type in graph_types:
    animate_aggregative(results_z[graph_type], target_positions, results_s[graph_type], graph_type)