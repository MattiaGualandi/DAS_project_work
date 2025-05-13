import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from utils import create_graph, gradient_tracking, aggregative_cost_fcn

np.random.seed(0)

# Parameters
NN = 6          # Number of agents and respective targets
d = 2           # Dimension of the problem
eps = 1e-20     # Tolerance for convergence
maxIters = 1000 # Maximum number of iterations
alpha = 0.01    # Step size

# Generate random targets' locations
target_location = np.random.uniform(size=(NN, d))

# Allocate target locations (z) for all iterations and set initial value to zero
z = np.zeros((maxIters, NN, d)) 

# Create aggregative cost functions for each agent
agg_cost_fcns = [aggregative_cost_fcn(target_location[i]) for i in range(NN)]

