from matplotlib.pylab import axes
import networkx as nx
import numpy as np
import math
import matplotlib.pyplot as plt


# Function to create communication graph
def create_graph(NN, topology="erdos", p_er=0.5):
    if topology == "erdos":
        while True:
            G = nx.erdos_renyi_graph(NN, p_er)
            if nx.is_connected(G):
                break
    elif topology == "cycle":
        G = nx.cycle_graph(NN)
    elif topology == "path":
        G = nx.path_graph(NN)
    elif topology == "star":
        G = nx.star_graph(NN - 1)
    else:
        raise ValueError("Unknown topology type")

    Adj = nx.adjacency_matrix(G).toarray()

    # Metropolis-Hastings weights
    A = np.zeros((NN, NN))
    for i in range(NN):
        for j in range(NN):
            if Adj[i, j] == 1:
                A[i, j] = 1 / (1 + max(np.sum(Adj[i]), np.sum(Adj[j])))
        A[i, i] = 1 - np.sum(A[i])
    # A is double stochastic
    return Adj, A, [list(G.neighbors(i)) for i in range(NN)]

# Function to create a set of points (for targets) uniformly spread on a circle or randomly distributed
def make_target_points(num_pts, center_pt=(0, 0), rad=50):
    cx, cy = center_pt
    points = []
    for i in range(num_pts):
        angle = 2 * np.pi * i / num_pts
        x = cx + rad * np.cos(angle)
        y = cy + rad * np.sin(angle)
        points.append((x, y))
    return np.array(points).tolist()

# Cost function and phi function for aggregative algorithm
def aggregative_cost_fcn(target_locations, gamma=0.5):
    ax = target_locations.ndim - 1
    def cost_fcn(zk, sigmas):
        vals = gamma * np.linalg.norm(zk - target_locations, axis=ax)**2 + (1-gamma)* np.linalg.norm(zk - sigmas, axis=ax)**2
        grads_z = 2 * (gamma * (zk - target_locations) + (1-gamma) * (zk - sigmas))
        grads_sigma = -2 * (1-gamma) * (zk - sigmas) 
        print('cost function no collision avoidance')
        return vals, grads_z, grads_sigma
    return cost_fcn

def aggregative_collision_avoidance_cost_fcn(target_locations, gamma=0.5, d_safe=0.05, kappa=0.002):
    ax = target_locations.ndim - 1
    def cost_fcn(z_i_k, z_j_k, sigmas):
        avoid_val = 0.0
        avoid_grad = np.array([0.0, 0.0])
        for z_j in z_j_k:
            avoid_val += -np.log(np.linalg.norm(z_i_k - z_j)**2 - d_safe**2)
            term_1 = (-2 * kappa * (z_i_k - z_j))
            term_2 = (np.linalg.norm(z_i_k - z_j)**2 - d_safe**2)
            avoid_grad += term_1 / term_2
        vals = gamma * np.linalg.norm(z_i_k - target_locations, axis=ax)**2 + (1-gamma)* np.linalg.norm(z_i_k - sigmas, axis=ax)**2 + kappa * avoid_val
        grads_z = 2 * (gamma * (z_i_k - target_locations) + (1-gamma) * (z_i_k - sigmas)) + avoid_grad
        grads_sigma = -2 * (1-gamma) * (z_i_k - sigmas)
        return vals, grads_z, grads_sigma
    return cost_fcn

def phi(z):
    return z, np.ones_like(z)

def plot_loss_and_gradient(results_cost, results_gradient):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot cost evolution 
    axes[0].semilogy(results_cost, label="Centralized Cost", color='blue', linewidth=2)
    axes[0].set_title("Cost over Iterations")
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Cost")
    axes[0].grid(True)
    axes[0].legend()

    # Plot gradient norm evolution
    axes[1].semilogy(results_gradient, label="Centralized Gradient Norm", color='orange', linewidth=2)
    axes[1].set_title("Gradient Norm over Iterations")
    axes[1].set_xlabel("Iterations")
    axes[1].set_ylabel("Gradient Norm")
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    plt.show()
