import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math

# Functions Task 1.1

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

def quadratic_cost_fcn(QQ, rr):
    def cost_fcn(zz):
        zQz = np.einsum('ni,nij,nj->n', zz, QQ, zz)
        rz = np.einsum('ni,ni->n', rr, zz)
        val = 0.5 * zQz + rz

        grad = np.einsum('nij,nj->ni', QQ, zz) + rr
        return val, grad
    return cost_fcn

def gradient_tracking(A, z, cost_fcns, alpha, eps, maxIters):

    # A is the adjacency matrix of the graph
    # z is the initialized state of the agents
    # cost_fcn is a list of cost functions for each agent
    # alpha is the step size for the gradient descent
    # eps is the convergence threshold
    # maxIters is the maximum number of iterations for the algorithm

    NN = A.shape[0]

    cost_distributed = np.zeros(maxIters)       # Allocate cost for all iterations
    s = np.zeros_like(z)                        # Allocate s for all iterations 
    gradient_norms = np.zeros(maxIters)         # Allocate gradient norms for all iterations

    costs, s[0] = cost_fcns(z[0])               # Initialize s and cost for the first iteration
    cost_distributed[0] = np.sum(costs)         # Cost as the sum of the local costs
    gradient_norms[0] = np.linalg.norm(np.sum(s[0]))  # Norm of the sum of the local gradients

    for k in range(maxIters - 1):
        # Update z 
        z[k + 1] = A @ z[k] - alpha * s[k]
        # Update s
        costs, grad_new = cost_fcns(z[k + 1])
        _, grad_old = cost_fcns(z[k])
        s[k + 1] = A @ s[k] + grad_new - grad_old
        # Compute values to plot
        cost_distributed[k+1] = np.sum(costs)                   # Cost as the sum of the local costs
        gradient_sum = np.sum(grad_new)                         # Gradient for the current iteration
        gradient_norms[k + 1] = np.linalg.norm(gradient_sum)    # Norm of the sum of the local gradients
        # Check for convergence
        if gradient_norms[k + 1] < eps:
            print(f"Converged at iteration {k + 1}")
            cost_distributed = cost_distributed[:k + 2]  # Trim the cost array to the number of iterations
            gradient_norms = gradient_norms[:k + 2]
            z = z[:k + 2]
            break
    return cost_distributed, gradient_norms, z

# Functions Task 1.2

def create_distance_matrix(robot_location, target_location, mu, sigma):
    NN, _ = robot_location.shape
    TT, _ = target_location.shape
    noisy_distance_matrix = np.zeros((NN, TT))
    distance_matrix = np.zeros((NN, TT))
    for i in range(NN):
        for j in range(TT):
            distance_matrix[i, j] = np.linalg.norm(robot_location[i] - target_location[j])

    # Add noise to the distance matrix
    noise = np.random.normal(loc=mu, scale=sigma, size=(NN, TT))

    noisy_distance_matrix = distance_matrix + noise 

    return noisy_distance_matrix, distance_matrix

def localization_cost_fcn(d_T, p):
    def cost_fcn(zz):
        NN, d = p.shape
        NN, TT = d_T.shape
        zz = zz.reshape(zz.shape[0], TT, d)
        cost = 0.0
        grad = np.zeros((NN, TT, d))

        for j in range(TT):
            residual = d_T[:,j]**2 - np.linalg.norm(zz[:, j] - p, axis=1)**2
            cost += residual**2
            grad[:, j] = -4 * residual.reshape(-1, 1) * (zz[:, j] - p)
        grad = grad.reshape(NN, TT*d)
        return cost, grad
    return cost_fcn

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

# Functions Task 2.1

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
    s = np.zeros_like(z)                    # Allocate s for all iterations
    v = np.zeros_like(z)                    # Allocate v for all iterations
    cost_distributed = np.zeros(maxIters)   # Allocate cost for all iterations
    gradient_norms = np.zeros(maxIters)     # Allocate gradient norms for all iterations
    
    s[0], _ = phis(z[0])                    # Initialize s with the contribution of z[0] to sigma estimate
    cost, grad_z_0, v[0] = cost_fcns(z[0], s[0])   # Initialize cost and v with the gradient respect to sigma of the cost function at z[0] and s[0]
    cost_distributed[0] = np.sum(cost)      # Cost as the sum of the local costs
    gradient_norms[0] = np.linalg.norm(np.sum(grad_z_0))  # Norm of the sum of the local gradients

    for k in range(maxIters - 1):
        # Compute values for update
        phi_old, phi_grad = phis(z[k])
        _, cost_grad_z_old, cost_grad_sigma_old = cost_fcns(z[k], s[k])
        # Update z, s, v, phi and cost
        z[k + 1] = z[k] - alpha * (cost_grad_z_old + v[k]*phi_grad)
        phi_new, _ = phis(z[k + 1])
        s[k + 1] = A @ s[k] + phi_new - phi_old
        cost_new, cost_grad_z_new, cost_grad_sigma_new = cost_fcns(z[k + 1], s[k + 1])
        v[k + 1] = A @ v[k] + cost_grad_sigma_new - cost_grad_sigma_old
        # Compute values to plot
        cost_distributed[k + 1] = np.sum(cost_new)              # Cost as the sum of the local costs
        gradient_sum = np.sum(cost_grad_z_new, axis=0)+1/NN*np.sum(cost_grad_sigma_new, axis=0)          # Gradient for the current iteration
        gradient_norms[k + 1] = np.linalg.norm(gradient_sum)    # Norm of the sum of the local gradients
        # Check for convergence
        if gradient_norms[k + 1] < eps:
            print(f"Converged at iteration {k + 1}")
            # Trim the arrays to the number of iterations
            cost_distributed = cost_distributed[:k + 2]
            gradient_norms = gradient_norms[:k + 2]
            z = z[:k + 2]
            s = s[:k + 2]
            break
    return cost_distributed, gradient_norms, z, s


def simulate_aggregative(positions, targets, estimates):
    """
    Visualizes the evolution of agent positions, their estimates of the barycenter, 
    and the true barycenter over time.
    
    Parameters:
    - positions: (iterations, N, 2) array of agent positions over time.
    - targets: (T, 2) array of fixed target positions (plotted but not used for dynamics).
    - estimates: (iterations, N, 2) array of barycenter estimates by each agent over time.
    """
    iterations, N, _ = estimates.shape
    _, _, d = positions.shape

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)

    # Initial plots
    agents_plot, = ax.plot([], [], 'ro', label='Robots')
    targets_plot, = ax.plot(targets[:, 0], targets[:, 1], 'ks', label='True Targets')
    estimates_plot, = ax.plot([], [], 'bo', alpha=0.5, label='Est. Barycenters')
    true_bary_plot, = ax.plot([], [], 'g*', markersize=12, label='True Barycenter')

    def update(frame):
        pos_frame = positions[frame]             # (N, 2)
        est_frame = estimates[frame]             # (N, 2)
        true_barycenter = pos_frame.mean(axis=0) # (2,)

        agents_plot.set_data(pos_frame[:, 0], pos_frame[:, 1])
        estimates_plot.set_data(est_frame[:, 0], est_frame[:, 1])
        true_bary_plot.set_data(true_barycenter[0], true_barycenter[1])
        ax.set_title(f"Iteration {frame}")
        return agents_plot, estimates_plot, true_bary_plot

    ani = FuncAnimation(fig, update, frames=range(0, iterations, 5), interval=50, blit=False)
    ax.legend()
    plt.grid(True)
    plt.show()


def animation_with_barycenters(XX, NN, n_x, horizon, Adj, ax, targets, sigma_hist, wait_time=0.05):
    axes_lim = (np.min(XX) - 1, np.max(XX) + 1)

    for tt in range(len(horizon)):
        # # Plot 2D trajectories
        # ax.plot(
        #     XX[:, 0:n_x*NN:n_x],
        #     XX[:, 1:n_x*NN:n_x],
        #     color="tab:gray",
        #     linestyle="dashed",
        #     alpha=0.5,
        # )

        xx_tt = XX[tt].reshape((NN, n_x))  # current positions

        # Plot targets
        ax.plot(targets[:, 0], targets[:, 1], 'ks', label='Targets')

        # Plot distributed barycenter estimates (one per agent)
        sigma_tt = sigma_hist[tt]  # shape (NN, 2)
        ax.plot(sigma_tt[:, 0], sigma_tt[:, 1], 'cx', label='Distributed σ_i')

        # Plot centralized barycenter
        bary_center = np.mean(xx_tt, axis=0)
        ax.plot(bary_center[0], bary_center[1], 'bo', markersize=10, label='Centralized Barycenter')

        # Plot agents and communication edges
        for ii in range(NN):
            p_i = xx_tt[ii]

            ax.plot(
                p_i[0],
                p_i[1],
                marker="o",
                markersize=15,
                fillstyle="full",
                color="tab:red",
            )

            # for jj in range(NN):
            #     if Adj[ii, jj] and jj > ii:
            #         p_j = xx_tt[jj]
            #         ax.plot(
            #             [p_i[0], p_j[0]],
            #             [p_i[1], p_j[1]],
            #             linewidth=1,
            #             color="steelblue",
            #             linestyle="solid",
            #         )

        ax.set_xlim(axes_lim)
        ax.set_ylim(axes_lim)
        ax.axis("equal")
        ax.set_xlabel("first component")
        ax.set_ylabel("second component")
        ax.set_title(f"Simulation time = {horizon[tt]:.2f} s")
        ax.legend()

        if tt == 0:
            ax.legend()

        plt.show(block=False)
        plt.pause(wait_time)
        ax.cla()

def generate_circle_points(center, radius, n_points):
    cx, cy = center
    return np.array([
        (cx + radius * math.cos(2 * math.pi * i / n_points),
         cy + radius * math.sin(2 * math.pi * i / n_points))
        for i in range(n_points)
    ])