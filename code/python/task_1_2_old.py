import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from utils import create_graph, gradient_tracking, localization_cost_fcn, simulate_localization, create_distance_matrix

np.random.seed(0)

# Parameters
NN = 20         # Number of agents
TT = 3          # Number of targets
d = 2           # Dimension of the problem
eps = 1e-7     # Tolerance for convergence
maxIters = 20000 # Maximum number of iterations
alpha = 0.003    # Step size

# Generate random agents' and targets' locations
robot_location = np.random.uniform(size=(NN, d))
target_location = np.random.uniform(size=(TT, d))

# Create distance matrix
# Parameters for measurements noise 
mu = 0     # mean of noise
sigma = 0.01  # standard deviation of noise

# Create distance matrix with and without noise
noisy_distance_matrix, distance_matrix = create_distance_matrix(robot_location, target_location, mu, sigma)

# Create localization cost functions for each agent

##
# Put the noisy distance matrix in the first argument to use the noisy measurements
loc_cost_fcns = localization_cost_fcn(noisy_distance_matrix, distance_matrix, robot_location)  # Vectorized cost function for all agents
##

# Find the optimal solution for performance comparison
cost_opt = np.sum(localization_cost_fcn(distance_matrix, robot_location)(target_location.reshape(1, TT, d))[0])
z_opt = target_location

# Create graphs and run Gradient Tracking for each topology
graph_types = ['erdos', 'cycle', 'path', 'star']

results_cost = {}
results_consensus_error = {}
results_gradient = {}
results_z = {}

for topology in graph_types:
    print(f"Running Gradient Tracking on {topology} graph...")

    z = np.zeros((maxIters, NN, TT*d))          # Allocate z for all iterations and set initial value to zero
    z[0] = np.random.rand(NN, TT*d)             # Random initialization of z
    cost_distributed = np.zeros(maxIters)       # Allocate cost for all iterations

    Adj, A = create_graph(NN, topology)         # Create the graph and adjacency matrix

    # Run Gradient Tracking
    cost_history, gradient_history, z = gradient_tracking(A, z, loc_cost_fcns, alpha, eps, maxIters)

    #Compute and save relevant metrics
    results_cost[topology] = cost_history
    results_gradient[topology] = gradient_history
    z_avg = np.mean(z, axis=1)
    results_consensus_error[topology] = np.linalg.norm(z - z_avg[:, None, :], axis=2)
    results_z[topology] = z

for topo in graph_types:
    print(f"Plotting results for {topo} topology...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Results for {topo} Topology", fontsize=16)

    # Plot the evolution of the cost
    axes[0].semilogy(results_cost[topo], label="Distributed Cost")
    axes[0].axhline(y=cost_opt, color='r', linestyle='--', label="Centralized Optimal Cost")
    axes[0].set_title("Cost Evolution")
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Cost (log scale)")
    axes[0].legend()
    axes[0].grid(True)

    # Plot the evolution of the gradient norm
    axes[1].semilogy(results_gradient[topo], label="Gradient Norm")
    axes[1].set_title("Gradient Norm Evolution")
    axes[1].set_xlabel("Iterations")
    axes[1].set_ylabel("Gradient Norm (log scale)")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout to fit the title
    plt.show()

    simulate_localization(robot_location, target_location, results_z[topo], topo)