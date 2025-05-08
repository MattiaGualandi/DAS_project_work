import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from utils import create_graph, gradient_tracking, localization_cost_fcn, simulate_localization

np.random.seed(0)

# Generate robot location
NN = 40
TT = 3
low = 0
high = 1
d = 2
maxIters = 1000
alpha = 0.01
Adj, A = create_graph(NN, p_er=0.5)

# robot_location = np.random.randint(low, high, size=(NN, d))
# target_location = np.random.randint(low, high, size=(TT, d))
robot_location = np.random.uniform(low, high, size=(NN, d))
target_location = np.random.uniform(low, high, size=(TT, d))

# print("Robot Location:")
# print(robot_location)   
# print("Target Location:")
# print(target_location)

noisy_distance_matrix = np.zeros((NN, TT))
distance_matrix = np.zeros((NN, TT))
for i in range(NN):
    for j in range(TT):
        distance_matrix[i, j] = np.linalg.norm(robot_location[i] - target_location[j])

mu = 0     # mean of noise
sigma = 0.01  # standard deviation of noise

noise = np.random.normal(loc=mu, scale=sigma, size=(NN, TT))

noisy_distance_matrix = distance_matrix + noise

loc_cost_fcns = [localization_cost_fcn(noisy_distance_matrix[i], robot_location[i]) for i in range(NN)]
# print("Distance Matrix:")
# print(distance_matrix)
# print("Noisy Distance Matrix:")
# print(noisy_distance_matrix)
# quit()

z = np.zeros((maxIters, NN, TT*d))
#z = np.random.rand(maxIters, NN, TT*d)

cost_opt = np.sum([localization_cost_fcn(distance_matrix[i], robot_location[i])(target_location)[0] for i in range(NN)])

results_cost, results_consensus = gradient_tracking(A, z, loc_cost_fcns, alpha, maxIters)
print("Results Cost Average:")
print(np.sum(results_cost[-1])) 
print("Results Consensus Average")
print(np.mean(results_consensus[-1], axis=0).reshape(TT, d))

simulate_localization(robot_location, target_location, z)





