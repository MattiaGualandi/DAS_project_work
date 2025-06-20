import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math

#Function task 1.1

# Build a connected graph and return adjacency and Metropolis-Hastings weights
# Supports: 'erdos', 'cycle', 'path', 'star'
def build_custom_graph(num_nodes, graph_type="erdos", probability_erdos=0.5):
    if graph_type == "erdos":
        while True:
            G = nx.erdos_renyi_graph(num_nodes, probability_erdos)
            if nx.is_connected(G):
                break
    elif graph_type == "cycle":
        G = nx.cycle_graph(num_nodes)
    elif graph_type == "path":
        G = nx.path_graph(num_nodes)
    elif graph_type == "star":
        G = nx.star_graph(num_nodes - 1)
    else:
        raise ValueError("Unknown graph type")
    adjacency = nx.adjacency_matrix(G).toarray()
    weights = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            if adjacency[i, j] == 1:
                weights[i, j] = 1 / (1 + max(np.sum(adjacency[i]), np.sum(adjacency[j])))
        weights[i, i] = 1 - np.sum(weights[i])
    return adjacency, weights

# Quadratic cost and gradient vectorized for all agents
def make_quadratic_cost(Q_matrix, r_vector):
    def cost_quad_fn(z):
        N = len(z)
        L = np.empty(N)
        G = np.empty_like(z)
        for i in range(N):
            Qi = Q_matrix[i]
            ri = r_vector[i]
            zi = z[i]
            L[i] = 0.5 * np.dot(zi, Qi @ zi) + np.dot(ri, zi)
            G[i] = Qi @ zi + ri
        return L, G
    return cost_quad_fn

# Distributed gradient tracking (agent-wise, with per-agent cost functions)
def initialize_tracking_states(cost_functions, initial_z):
    initial_costs, initial_grads = cost_functions(initial_z)
    total_cost = np.sum(initial_costs)
    total_grad_norm = np.linalg.norm(np.sum(initial_grads, axis=0))
    return initial_grads, total_cost, total_grad_norm

def update_states(adjacency, current_z, current_s, step_size, cost_functions):
    next_z = adjacency @ current_z - step_size * current_s
    cost_new, grad_new = cost_functions(next_z)
    _, grad_old = cost_functions(current_z)
    next_s = adjacency @ current_s + grad_new - grad_old
    return next_z, next_s, cost_new, grad_new

def run_gradient_tracking(adjacency_matrix, z, cost_functions, step_size, tolerance, max_iterations):
    cost_history = np.zeros(max_iterations)
    gradient_history = np.zeros(max_iterations)
    s = np.zeros_like(z)

    s[0], cost_history[0], gradient_history[0] = initialize_tracking_states(cost_functions, z[0])

    for iteration in range(max_iterations-1):
        z[iteration+1], s[iteration+1], cost_new, grad_new = update_states(adjacency_matrix, z[iteration], s[iteration], step_size, cost_functions)
        cost_history[iteration+1] = np.sum(cost_new)
        gradient_history[iteration+1] = np.linalg.norm(np.sum(grad_new, axis=0))

        if gradient_history[iteration+1] < tolerance:
            print(f"Converged at iteration {iteration+1}")
            return cost_history[:iteration+2], gradient_history[:iteration+2], z[:iteration+2]

    return cost_history, gradient_history, z


def plot_all_losses_and_gradients(results_cost, results_gradient, graph_types, cost_opt=None,plot_type=2):

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot cost evolution (adjusted by optimal cost)
    #plot_type = 1 for Cost Difference Evolution, 2 for Distributed Cost log scale
    if plot_type == 1:
        for graph_type in graph_types:
            axes[0].plot(results_cost[graph_type] - cost_opt, label=f"Cost Difference Evolution ({graph_type})")
    elif plot_type == 2:
        for graph_type in graph_types:
            axes[0].semilogy(results_cost[graph_type], label=f"Distributed Cost ({graph_type})")
        if cost_opt is not None:
            axes[0].axhline(y=cost_opt, color='r', linestyle='--', label="Centralized Optimal Cost")
    else:
        raise ValueError("Invalid plot type number. Use 1 or 2.")

    axes[0].set_title("Cost over Iterations")
    axes[0].set_xlabel("Iterations")
    axes[0].set_ylabel("Cost - Cost Optimal")
    axes[0].grid(True)
    axes[0].legend()

    # Plot gradient norm evolution
    for graph_type in graph_types:
        axes[1].semilogy(results_gradient[graph_type], label=f"Gradient Norm ({graph_type})")
    axes[1].set_title("Gradient Norm over Iterations")
    axes[1].set_xlabel("Iterations")
    axes[1].set_ylabel("Gradient Norm")
    axes[1].grid(True)
    axes[1].legend()

    plt.tight_layout()
    plt.show()

# Function for task 1.2

# Compute noisy and true distance matrices between agents and targets
def compute_distances(agent_pos, target_pos, noise_mean, noise_std):
    num_agents, _ = agent_pos.shape
    num_targets, _ = target_pos.shape
    noisy_dist = np.zeros((num_agents, num_targets))
    true_dist = np.zeros((num_agents, num_targets))
    for i in range(num_agents):
        for j in range(num_targets):
            true_dist[i, j] = np.linalg.norm(agent_pos[i] - target_pos[j])
    noise = np.random.normal(loc=noise_mean, scale=noise_std, size=(num_agents, num_targets))
    noisy_dist = true_dist + noise
    return noisy_dist, true_dist

# Localization cost and gradient for a single agent (not vectorized)
def make_localization_cost(target_dist, agent_pos):

    def cost_function(z):
        agent_num, dim = agent_pos.shape
        agent_num, target_num = target_dist.shape
        
        z = z.reshape(z.shape[0], target_num, dim)  # Shape: (N, NT, d), per-agent estimate of targets
        cost=0
        grad=np.zeros((agent_num, target_num, dim))

        for j in range(target_num):
            residual = target_dist[:,j]**2 - np.linalg.norm(z[:, j] - agent_pos, axis=1)**2
            cost += residual**2
            grad[:, j] = -4 * residual.reshape(-1, 1) * (z[:, j] - agent_pos)
        grad = grad.reshape(agent_num, target_num * dim)
        return cost, grad
    return cost_function


# Animate the evolution of agent target estimates in localization
def animate_localization(agent_pos, target_pos, est_traj, graph_label):
    num_steps, num_agents, _ = est_traj.shape
    num_targets, dim = target_pos.shape
    est_unpacked = est_traj.reshape((num_steps, num_agents, num_targets, dim))
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle(f"Animation for {graph_label} Topology", fontsize=16)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    agent_plot, = ax.plot(agent_pos[:, 0], agent_pos[:, 1], 'o', color='red', label='Agents', markersize=8)
    target_plot, = ax.plot(target_pos[:, 0], target_pos[:, 1], 's', color='black', label='True Targets', markersize=10)
    colors = plt.cm.viridis(np.linspace(0, 1, num_targets))
    est_scatter = [ax.plot([], [], 'o', color=colors[i], alpha=0.5, label=f'Est. Target {i+1}')[0] for i in range(num_targets)]
    def update(frame):
        for t in range(num_targets):
            est_t = est_unpacked[frame, :, t, :]
            est_scatter[t].set_data(est_t[:, 0], est_t[:, 1])
        ax.set_title(f"Iteration {frame}")
        return est_scatter
    ani = FuncAnimation(fig, update, frames=range(0, num_steps, 5), interval=10, blit=False, repeat=False)
    ax.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

# Function for task 2.1

# Generate points roughly on a circle, but with random perturbation
def make_circle_points(center_pt, rad, num_pts):
    cx, cy = center_pt
    points = []
    for i in range(num_pts):
        angle = 2 * np.pi * i / num_pts
        x = cx + rad * np.cos(angle)
        y = cy + rad * np.sin(angle)
        points.append((x, y))
    return np.array(points)

# Aggregative cost and gradients for a single agent (not vectorized)
def make_aggregative_cost(target_pos, balance_param=0.5):
    def cost_fn(z_var, barycenter):
        # z_var and barycenter are (dim,)
        cost = balance_param * np.linalg.norm(z_var - target_pos)**2 + (1-balance_param) * np.linalg.norm(z_var - barycenter)**2
        grad_agent = 2 * (balance_param * (z_var - target_pos) + (1-balance_param) * (z_var - barycenter))
        grad_bary = -2 * (1-balance_param) * (z_var - barycenter)
        return cost, grad_agent, grad_bary
    return cost_fn

# Identity mapping for aggregative tracking, per agent
def phi(z_var):
    return z_var, np.ones_like(z_var)

# Distributed aggregative tracking (agent-wise, with per-agent cost/phi functions)
def initialize_aggregative_states(z0, phis, cost_fcns):
    s0, phi_grad = phis(z0)
    costs, grad_z0, v0 = cost_fcns(z0, s0)
    return s0, v0, phi_grad, grad_z0

def compute_centralized_gradient(z_k, phis, cost_fcns):
    phi_k, phi_grad_k = phis(z_k)
    sigma = np.mean(phi_k, axis=0)
    costs, grad_z_centr, grad_sigma_centr = cost_fcns(z_k, sigma)
    gradient = grad_z_centr + phi_grad_k * np.mean(grad_sigma_centr, axis=0)
    return np.sum(costs), gradient, phi_k, phi_grad_k, grad_sigma_centr

def update_aggregative_states(k, A, z, s, v, phis, cost_fcns, alpha):
    phi_old, phi_grad_old = phis(z[k])
    _, grad_z_old, grad_sigma_old = cost_fcns(z[k], s[k])

    z[k + 1] = z[k] - alpha * (grad_z_old + v[k] * phi_grad_old)

    phi_new, _ = phis(z[k + 1])
    s[k + 1] = A @ s[k] + phi_new - phi_old

    _, _, grad_sigma_new = cost_fcns(z[k + 1], s[k + 1])
    v[k + 1] = A @ v[k] + grad_sigma_new - grad_sigma_old

    return z, s, v

def run_aggregative_tracking(A, z, cost_fcns, phis, alpha, eps, maxIters):
    NN = A.shape[0]
    s = np.zeros_like(z)
    v = np.zeros_like(z)
    gradient_norm = np.zeros(maxIters)
    cost_centralized = np.zeros(maxIters)

    s[0], v[0], phi_grad, grad_z_0 = initialize_aggregative_states(z[0], phis, cost_fcns)
    cost_centralized[0], gradient, _, _, _ = compute_centralized_gradient(z[0], phis, cost_fcns)
    gradient_norm[0] = np.linalg.norm(gradient)

    for k in range(maxIters - 1):
        z, s, v = update_aggregative_states(k, A, z, s, v, phis, cost_fcns, alpha)

        cost_centralized[k + 1], gradient, phi_k, phi_grad_k, grad_sigma_k = compute_centralized_gradient(z[k + 1], phis, cost_fcns)
        gradient_norm[k + 1] = np.linalg.norm(gradient)

        if gradient_norm[k + 1] < eps:
            print(f"Converged at iteration {k + 1}")
            cost_centralized = cost_centralized[:k + 2]
            gradient_norm = gradient_norm[:k + 2]
            z = z[:k + 2]
            s = s[:k + 2]
            break

    return cost_centralized, gradient_norm, z, s


# Animate the evolution of agent and barycenter estimates
def animate_aggregative(agent_traj, target_pos, bary_traj, graph_label):
    num_steps, num_agents, _ = bary_traj.shape
    _, _, dim = agent_traj.shape
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.suptitle(f"Animation for {graph_label} Topology", fontsize=16, color='black')
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    agent_plot, = ax.plot([], [], 'o', color='red', label='Agents', markersize=8)
    target_plot, = ax.plot(target_pos[:, 0], target_pos[:, 1], 's', color='green', label='True Targets', markersize=10)
    bary_plot, = ax.plot([], [], 'o', color='blue', alpha=0.5, label='Barycenters', markersize=8)
    true_bary_plot, = ax.plot([], [], '*', color='orange', markersize=16, label='True Barycenter')
    def update(frame):
        if frame >= num_steps:
            return []
        agent_frame = agent_traj[frame]
        bary_frame = bary_traj[frame]
        true_bary = agent_frame.mean(axis=0)
        agent_plot.set_data(agent_frame[:, 0], agent_frame[:, 1])
        bary_plot.set_data(bary_frame[:, 0], bary_frame[:, 1])
        true_bary_plot.set_data([true_bary[0]], [true_bary[1]])
        ax.set_title(f"Iteration {frame}", color='black')
        return agent_plot, bary_plot, true_bary_plot
    ani = FuncAnimation(fig, update, frames=range(0, num_steps, 5), interval=50, blit=False, repeat=False)
    ax.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()