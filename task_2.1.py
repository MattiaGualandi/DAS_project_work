import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from utils import create_graph, gradient_tracking, aggregative_cost_fcn, aggregative_tracking, phi, generate_circle_points, simulate_aggregative

np.random.seed(0)

# Parameters
NN = 20          # Number of agents and respective targets
d = 2           # Dimension of the problem
eps = 1e-13     # Tolerance for convergence
maxIters = 5000 # Maximum number of iterations
alpha = 0.005   # Step size

# Generate random targets' locations
# target_location = np.random.uniform(size=(NN, d))
target_location = generate_circle_points(center=(0,0), radius=1, n_points=NN) # Uncomment to use circle points

# Create aggregative cost functions for each agent
agg_cost_fcns = aggregative_cost_fcn(target_location)

#cost_opt = np.sum(aggregative_cost_fcn(target_location)[0])
# z_opt = target_location

# Create graphs and run Gradient Tracking for each topology
graph_types = ['erdos', 'cycle', 'path', 'star']

results_cost = {}
results_gradient = {}
results_z = {}
results_s = {} 

for topology in graph_types:
    print(f"Running Gradient Tracking on {topology} graph...")

    z = np.zeros((maxIters, NN, d))          # Allocate z for all iterations and set initial value to zero
    z[0] = np.random.rand(NN, d)             # Random initialization of z
    cost_distributed = np.zeros(maxIters)       # Allocate cost for all iterations

    Adj, A = create_graph(NN, topology)         # Create the graph and adjacency matrix

    # Run Gradient Tracking
    cost_history, gradient_history, z, s = aggregative_tracking(A, z, agg_cost_fcns, phi, alpha, eps, maxIters)

    results_gradient[topology] = gradient_history
    results_cost[topology] = cost_history
    results_z[topology] = z
    results_s[topology] = s



for topology in graph_types:
    print(f"Plotting results for {topology} topology...")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Results for {topology} Topology", fontsize=16)

    # Plot the evolution of the cost
    axes[0].semilogy(results_cost[topology], label="Distributed Cost")
    axes[0].set_title("Cost Evolution")
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Cost (log scale)")
    axes[0].legend()
    axes[0].grid(True)

    # Plot the evolution of the gradient norm
    axes[1].semilogy(results_gradient[topology], label="Gradient Norm")
    axes[1].set_title("Gradient Norm Evolution")
    axes[1].set_xlabel("Iterations")
    axes[1].set_ylabel("Gradient Norm (log scale)")
    axes[1].legend()
    axes[1].grid(True)

    simulate_aggregative(results_z[topology], target_location, results_s[topology], topology)