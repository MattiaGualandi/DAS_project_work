import json
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
sys.path.append(os.getcwd())
from utils_ros2 import aggregative_cost_fcn, phi
from globals import N, D, MAX_ITER, GAMMA, TARGET_LOCATIONS

# Load JSON data
with open('aggregated_data.json', 'r') as f:
    data = json.load(f)

# Get relevant parameters
N = N
d = D
max_iters = MAX_ITER + 1
target_locations = TARGET_LOCATIONS
gamma = GAMMA

# Initialize arrays to store z and s histories
z_history = np.zeros((N, max_iters, 2))
s_history = np.zeros((N, max_iters, 2))

for i in range(N):
    agent_data = data[str(i)]
    z_history[i] = np.array(agent_data["z"])
    s_history[i] = np.array(agent_data["s"])

# Reshape to (num_iterations, num_agents, 2)
z_history = z_history.transpose(1, 0, 2)
s_history = s_history.transpose(1, 0, 2)


# Initialize containers
costs_all = np.zeros((max_iters))
grads_all = np.zeros((max_iters))

# Define the aggregative cost function
agg_cost_fcn = aggregative_cost_fcn(target_locations, gamma = gamma)

for k in range(max_iters):
    # Compute values to plot (Centralized)
    phi_val, phi_grad = phi(z_history[k])
    sigma = np.mean(phi_val, axis=0)             # Actual Baricenter at current iteration
    costs, cost_grad_z_centr, cost_grad_sigma_centr = agg_cost_fcn(z_history[k], sigma)                # Compute centralized cost and gradients
    gradient = cost_grad_z_centr + phi_grad * np.mean(cost_grad_sigma_centr, axis=0)    # Centralized gradient for the current iteration

    costs_all[k] = np.sum(costs)             # Cost as the sum of the local costs
    grads_all[k] = np.linalg.norm(gradient)     # Norm of the gradient

# Convert to numpy arrays for easy averaging
iterations = np.arange(max_iters)

# Plot cost and gradient norm history
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Cost Plot
ax1.semilogy(iterations, costs_all, label="Centralized Cost")
ax1.set_title("Cost over Iterations")
ax1.set_xlabel("Iteration")
ax1.set_ylabel("Cost")
ax1.grid(True)
ax1.legend()

# Gradient Norm Plot
ax2.semilogy(iterations, grads_all, label="Centralized Gradient Norm")
ax2.set_title("Gradient Norm over Iterations")
ax2.set_xlabel("Iteration")
ax2.set_ylabel("Gradient Norm")
ax2.grid(True)
ax2.legend()

plt.tight_layout()
plt.show()

