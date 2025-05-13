# Functions Task 1

import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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
    return Adj, A 

def create_distance_matrix(robot_location, target_location, mu, sigma):
    NN, _ = robot_location.shape
    TT, _ = target_location.shape
    noisy_distance_matrix = np.zeros((NN, TT))
    distance_matrix = np.zeros((NN, TT))
    for i in range(NN):
        for j in range(TT):
            distance_matrix[i, j] = np.linalg.norm(robot_location[i] - target_location[j])

    noise = np.random.normal(loc=mu, scale=sigma, size=(NN, TT))

    noisy_distance_matrix = distance_matrix + noise 

    return noisy_distance_matrix, distance_matrix

def quadratic_cost_fcn(QQ, rr):
    def cost_fcn(zz):
        val = 0.5 * (zz.T @ QQ @ zz) + rr.T @ zz
        grad = np.array(QQ @ zz + rr)
        return val, grad
    return cost_fcn

def localization_cost_fcn(d_i_T, p_i):
    def cost_fcn(zz):
        d = p_i.shape[0]
        TT = d_i_T.shape[0]
        zz = zz.reshape(TT, d)
        TT = d_i_T.shape[0]
        cost_i = 0.0
        grad_i = np.zeros_like(zz)

        for j in range(TT):
            #print(d_i_T.shape, p_i.shape, zz.shape)
            residual = d_i_T[j]**2 - np.linalg.norm(zz[j] - p_i)**2
            cost_i += residual**2
            grad_i[j] = -4 * residual * (zz[j] - p_i)
        grad_i = grad_i.flatten()
        return cost_i, grad_i
    return cost_fcn

def gradient_tracking(A, z, cost_fcn, alpha, eps, maxIters):

    # A is the adjacency matrix of the graph
    # z is the initialized state of the agents
    # cost_fcn is a list of cost functions for each agent
    # alpha is the step size for the gradient descent
    # eps is the convergence threshold
    # maxIters is the maximum number of iterations for the algorithm

    NN = A.shape[0]

    cost_distributed = np.zeros(maxIters)   # Allocate cost for all iterations
    s = np.zeros_like(z)                    # Allocate s for all iterations 
    gradient_norms = np.zeros(maxIters)     # Allocate gradient norms for all iterations
    
    for i in range(NN):
        _, s[0, i] = cost_fcn[i](z[0, i])   # Initialize s with the gradient of the cost function at z[0]

    for k in range(maxIters - 1):
        z[k + 1] = A @ z[k] - alpha * s[k]
        s[k + 1] = A @ s[k]
        gradient_sum = np.zeros_like(z[0, 0])  # Initialize gradient sum for the current iteration
        for i in range(NN):
            _, grad_new = cost_fcn[i](z[k + 1, i])
            _, grad_old = cost_fcn[i](z[k, i])
            s[k + 1, i] += grad_new - grad_old
            cost_distributed[k] += cost_fcn[i](z[k, i])[0]
            gradient_sum += grad_new
    
        # Compute the norm of the sum of the local gradients
        gradient_norms[k + 1] = np.linalg.norm(gradient_sum)
        # Check for convergence
        if gradient_norms[k + 1] < eps:
            print(f"Converged at iteration {k + 1}")
            break

    # Compute the cost for the last iteration with the last z value
    cost_distributed[-1] = np.sum([cost_fcn[i](z[-1, i])[0] for i in range(NN)])

    return cost_distributed, gradient_norms, z

def simulate_localization(positions, targets, estimates):
    iterations, N, _ = estimates.shape
    T, d = targets.shape
    estimates_unpacked = estimates.reshape((iterations, N, T, d))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Plot fixed positions
    agents_plot, = ax.plot(positions[:, 0], positions[:, 1], 'ro', label='Robots')
    targets_plot, = ax.plot(targets[:, 0], targets[:, 1], 'ks', label='True Targets')

    # Create one scatter plot per target estimate
    estimate_scatter = [ax.plot([], [], 'bo', alpha=0.5, label=f'Est. Target {i+1}')[0] for i in range(T)]

    def update(frame):
        for t in range(T):
            estimates_t = estimates_unpacked[frame, :, t, :]  # (N, 2)
            estimate_scatter[t].set_data(estimates_t[:, 0], estimates_t[:, 1])
        ax.set_title(f"Iteration {frame}")
        return estimate_scatter

    ani = FuncAnimation(fig, update, frames=range(0, iterations, 5), interval=10, blit=False)
    ax.legend()
    plt.grid(True)
    plt.show()

def aggregative_cost_fcn(target_locations, gamma=0.5):
    def cost_fcn(zk, sigmas):
        vals = gamma * np.linalg.norm(zk - target_locations, axis=1)**2 + (1-gamma)* np.linalg.norm(zk - sigmas, axis=1)**2
        grads_z = 2 * (gamma * (zk - target_locations) + (1-gamma) * (zk - sigmas))
        grads_sigma = -2 * (1-gamma) * (zk - sigmas) 
        return vals, grads_z, grads_sigma
    return cost_fcn

def phi(z):
    vals = z
    grads = np.ones_like(z)
    return vals, grads

def aggregative_tracking(A, z, cost_fcns , phis, alpha, eps, maxIters):
    NN = A.shape[0]
    cost_distributed = np.zeros(maxIters)   # Allocate cost for all iterations
    s = np.zeros_like(z)                    # Allocate s for all iterations
    v = np.zeros_like(z)                    # Allocate v for all iterations 
    gradient_norms = np.zeros(maxIters)     # Allocate gradient norms for all iterations
    
    s[0], _ = phis(z[0])                    # Initialize s with the contribution of z[0] to sigma estimate
    _, _, v[0] = cost_fcns(z[0], s[0])      # Initialize v with the gradient respect to sigma of the cost function at z[0] and s[0]

    for k in range(maxIters - 1):
        z[k + 1] = z[k] - alpha * (cost_fcns(z[k], s[k])[1] + v[k]*phis(z[k])[1])
        s[k + 1] = A @ s[k] + phis(z[k+1])[0] - phis(z[k])[0]
        v[k + 1] = A @ v[k] + cost_fcns(z[k+1], s[k+1])[2] - cost_fcns(z[k], s[k])[2]
        gradient_sum = np.zeros_like(z[0, 0])  # Initialize gradient sum for the current iteration
        cost_distributed[k] = np.sum(cost_fcns(z[k], s[k])[0])
        gradient_sum = np.sum(cost_fcns(z[k +1], s[k + 1])[1], axis=0)
        # Compute the norm of the sum of the local gradients
        gradient_norms[k + 1] = np.linalg.norm(gradient_sum)

        ### Arrived here
        
        # Check for convergence
        if gradient_norms[k + 1] < eps:
            print(f"Converged at iteration {k + 1}")
            break

    # Compute the cost for the last iteration with the last z value
    cost_distributed[-1] = np.sum([cost_fcn[i](z[-1, i], z[-1])[0] for i in range(NN)])

    return cost_distributed, gradient_norms, z