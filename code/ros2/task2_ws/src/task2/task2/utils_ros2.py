import networkx as nx
import numpy as np
import math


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

# Function to create a set of points (for targets) uniformly spread on a circle
def generate_circle_points(center, radius, n_points):
    cx, cy = center
    return np.array([
        (cx + radius * math.cos(2 * math.pi * i / n_points),
         cy + radius * math.sin(2 * math.pi * i / n_points))
        for i in range(n_points)
    ]).tolist()

# Cost function and phi function for aggregative algorithm
def aggregative_cost_fcn(target_locations, gamma=0.5):
    ax = target_locations.ndim - 1
    def cost_fcn(zk, sigmas):
        vals = gamma * np.linalg.norm(zk - target_locations, axis=ax)**2 + (1-gamma)* np.linalg.norm(zk - sigmas, axis=ax)**2
        grads_z = 2 * (gamma * (zk - target_locations) + (1-gamma) * (zk - sigmas))
        grads_sigma = -2 * (1-gamma) * (zk - sigmas) 
        return vals, grads_z, grads_sigma
    return cost_fcn

def phi(z):
    vals = z
    grads = np.ones_like(z)
    return vals, grads