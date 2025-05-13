import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from utils import create_graph, gradient_tracking, aggregative_cost_fcn, aggregative_tracking, phi, animation_with_barycenters

np.random.seed(0)

# Parameters
NN = 20          # Number of agents and respective targets
d = 2           # Dimension of the problem
eps = 1e-20     # Tolerance for convergence
maxIters = 1000 # Maximum number of iterations
alpha = 0.01    # Step size

# Generate random targets' locations
target_location = np.random.uniform(size=(NN, d))

# Create aggregative cost functions for each agent
agg_cost_fcns = aggregative_cost_fcn(target_location)

#cost_opt = np.sum(aggregative_cost_fcn(target_location)[0])
# z_opt = target_location

# Create graphs and run Gradient Tracking for each topology
# graph_types = ['erdos', 'cycle', 'path', 'star']
graph_types = ['erdos']

results_cost = {}
results_consensus_error = {}
results_gradient = {}
results_z = {}

for topology in graph_types:
    print(f"Running Gradient Tracking on {topology} graph...")

    z = np.zeros((maxIters, NN, d))          # Allocate z for all iterations and set initial value to zero
    z[0] = np.random.rand(NN, d)             # Random initialization of z
    cost_distributed = np.zeros(maxIters)       # Allocate cost for all iterations

    Adj, A = create_graph(NN, topology)         # Create the graph and adjacency matrix

    # Run Gradient Tracking
    cost_history, gradient_history, z, s = aggregative_tracking(A, z, agg_cost_fcns, phi, alpha, eps, maxIters)

Tmax = 5 # maximum time for the simulation
dt = 0.01 # "discretization step"
horizon = np.arange(0, Tmax+dt, dt) 
fig, ax = plt.subplots()
animation_with_barycenters(z.reshape(maxIters, NN*d), NN, 2, horizon, Adj, ax, target_location, s)
plt.show()
