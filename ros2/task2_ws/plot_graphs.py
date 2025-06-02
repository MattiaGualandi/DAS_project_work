import json
import matplotlib.pyplot as plt
import numpy as np
import os
import sys
sys.path.append(os.getcwd())
from utils import generate_circle_points, aggregative_cost_fcn, phi

# Load JSON data
with open('aggregated_data.json', 'r') as f:
    data = json.load(f)

# Get relevant parameters
N = len(data)
num_iterations = len(data["0"]["z"])
target_locations = generate_circle_points(center=(0,0), radius=50, n_points=N)

# Initialize arrays to store z and s histories
z_history = np.zeros((N, num_iterations, 2))
s_history = np.zeros((N, num_iterations, 2))

for i in range(N):
    agent_data = data[str(i)]
    z_history[i] = np.array(agent_data["z"])
    s_history[i] = np.array(agent_data["s"])

# Reshape to (num_iterations, num_agents, 2)
z_history = z_history.transpose(1, 0, 2)
s_history = s_history.transpose(1, 0, 2)


# Initialize containers
costs_all = np.zeros((num_iterations))
grads_all = np.zeros((num_iterations))

# Define the aggregative cost function
agg_cost_fcn = aggregative_cost_fcn(target_locations)

#Initialize cost and gradient for the first iteration
_, phi_grad = phi(z_history[0])
costs, cost_grad_z_centr, cost_grad_sigma_centr = agg_cost_fcn(z_history[0], np.mean(z_history[0], axis = 0))
print("costs", costs)
costs_all[0] = np.sum(costs)             # Cost as the sum of the local costs
gradient = cost_grad_z_centr + (1/N) * phi_grad * np.sum(cost_grad_sigma_centr, axis=0)    # Centralized gradient for the first iteration
grads_all[0] = np.linalg.norm(gradient)     # Norm of the gradient

for k in range(num_iterations - 1):
    # Compute values for update
    phi_old, phi_grad_old = phi(z_history[k])
    _, cost_grad_z_old, cost_grad_sigma_old = agg_cost_fcn(z_history[k], np.mean(z_history[k], axis = 0))
    # Update z, s, v, phi and cost
    phi_new, phi_grad_new = phi(z_history[k + 1])
    cost_new, cost_grad_z_new, cost_grad_sigma_new = agg_cost_fcn(z_history[k + 1], np.mean(z_history[k+1], axis = 0))
    # # Compute values to plot (Distributed estimations)
    # cost_distributed[k + 1] = np.sum(cost_new)              
    # gradient = cost_grad_z_new + phi_grad_new * v[k + 1]    #v[k + 1] tends to 1/NN* np.sum(cost_grad_sigma_new, axis=0) 
    # gradient_norm[k + 1] = np.linalg.norm(gradient)

    # Compute values to plot (Centralized)
    sigma = 1/N * np.sum(z_history[k + 1], axis=0)             # Actual Baricenter at current iteration
    costs, cost_grad_z_centr, cost_grad_sigma_centr = agg_cost_fcn(z_history[k + 1], sigma)                # Compute centralized cost and gradients
    costs_all[k + 1] = np.sum(costs)             # Cost as the sum of the local costs
    gradient = cost_grad_z_centr + (1/N) * phi_grad_new*np.sum(cost_grad_sigma_centr, axis=0)    # Centralized gradient for the current iteration
    grads_all[k + 1] = np.linalg.norm(gradient)     # Norm of the gradient

# Convert to numpy arrays for easy averaging
iterations = np.arange(num_iterations)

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

