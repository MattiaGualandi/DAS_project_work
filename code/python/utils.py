import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import math

# Build a connected graph and return adjacency and Metropolis-Hastings weights
# Supports: small_world, complete, barabasi, random_regular
def build_custom_graph(num_nodes, graph_type="small_world", **kwargs):
    if graph_type == "small_world":
        # Watts-Strogatz small-world graph
        k = kwargs.get('k', 4)
        p = kwargs.get('p', 0.3)
        while True:
            graph = nx.watts_strogatz_graph(num_nodes, k, p)
            if nx.is_connected(graph):
                break
    elif graph_type == "complete":
        # Complete graph
        graph = nx.complete_graph(num_nodes)
    elif graph_type == "barabasi":
        # Barabasi-Albert scale-free graph
        graph = nx.barabasi_albert_graph(num_nodes, kwargs.get('m', 2))
    elif graph_type == "random_regular":
        # Find a valid degree d so that num_nodes * d is even
        for d_try in range(2, num_nodes, 1):
            if (num_nodes * d_try) % 2 == 0:
                d = d_try
                break
        else:
            raise ValueError(f"Cannot find valid degree for random_regular with num_nodes={num_nodes}")
        while True:
            graph = nx.random_regular_graph(d, num_nodes)
            if nx.is_connected(graph):
                break
    else:
        raise ValueError("Unknown graph type")
    adjacency = nx.adjacency_matrix(graph).toarray()
    weights = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        for j in range(num_nodes):
            if adjacency[i, j] == 1:
                weights[i, j] = 1 / (1 + max(np.sum(adjacency[i]), np.sum(adjacency[j])))
        weights[i, i] = 1 - np.sum(weights[i])
    return adjacency, weights

# Quadratic cost and gradient for a single agent (not vectorized)
def make_quadratic_cost(Q_matrix, r_vector):
    def cost_fn(z_var):
        # Compute local quadratic cost for this agent
        cost = 0.5 * z_var @ Q_matrix @ z_var + r_vector @ z_var
        grad = Q_matrix @ z_var + r_vector
        return cost, grad
    return cost_fn

# Distributed gradient tracking (agent-wise, with per-agent cost functions)
def run_gradient_tracking(weight_matrix, state_traj, cost_fns, step_size, tol, max_steps):
    num_agents = weight_matrix.shape[0]
    flat_dim = state_traj.shape[2]
    state_dim = 2
    if flat_dim == state_dim:
        # Quadratic case: each agent's state is (2,)
        def get_agent_state(z):
            return z
    elif flat_dim % state_dim == 0:
        # Localization case: each agent's state is (num_targets * 2,)
        num_targets = flat_dim // state_dim
        def get_agent_state(z):
            return z.reshape(num_targets, state_dim)
    else:
        raise ValueError("State dimension is not compatible with 2D targets or quadratic.")
    cost_history = np.zeros(max_steps)
    grad_state = np.zeros_like(state_traj)
    grad_norms = np.zeros(max_steps)
    costs = np.zeros(num_agents)
    # Initial cost and gradient for each agent
    for i in range(num_agents):
        agent_state = get_agent_state(state_traj[0, i])
        costs[i], grad = cost_fns[i](agent_state)
        grad_state[0, i] = grad
    cost_history[0] = np.sum(costs)
    grad_norms[0] = np.linalg.norm(np.sum(grad_state[0], axis=0))
    for t in range(max_steps - 1):
        costs_new = np.zeros(num_agents)
        grad_new = np.zeros_like(grad_state[t])
        grad_old = np.zeros_like(grad_state[t])
        # Single loop for all per-agent computations
        for i in range(num_agents):
            # Update z for agent i
            state_traj[t + 1, i] = np.dot(weight_matrix[i], state_traj[t]) - step_size * grad_state[t, i]
            # Compute new cost and gradient for agent i
            agent_state_new = get_agent_state(state_traj[t + 1, i])
            agent_state_old = get_agent_state(state_traj[t, i])
            costs_new[i], grad_new[i] = cost_fns[i](agent_state_new)
            _, grad_old[i] = cost_fns[i](agent_state_old)
        # Update gradient estimate for each agent (can be done in same loop, but kept separate for clarity)
        for i in range(num_agents):
            grad_state[t + 1, i] = np.dot(weight_matrix[i], grad_state[t]) + grad_new[i] - grad_old[i]
        cost_history[t + 1] = np.sum(costs_new)
        grad_norms[t + 1] = np.linalg.norm(np.sum(grad_new, axis=0))
        if grad_norms[t + 1] < tol:
            print(f"Converged at step {t + 1}")
            cost_history = cost_history[:t + 2]
            grad_norms = grad_norms[:t + 2]
            state_traj = state_traj[:t + 2]
            break
    return cost_history, grad_norms, state_traj

# Compute noisy and true distance matrices between agents and targets
def compute_noisy_distances(agent_pos, target_pos, noise_mean, noise_std):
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
def make_localization_cost(dist_row, agent_pos):
    def cost_fn(z_var):
        # z_var is (num_targets, dim)
        cost = 0.0
        grad = np.zeros_like(z_var)
        for j in range(z_var.shape[0]):
            residual = dist_row[j]**2 - np.linalg.norm(z_var[j] - agent_pos)**2
            cost += residual**2
            grad[j] = -4 * residual * (z_var[j] - agent_pos)
        grad = grad.reshape(-1)
        return cost, grad
    return cost_fn

# Animate the evolution of agent target estimates in localization
def animate_localization(agent_pos, target_pos, est_traj, graph_label):
    num_steps, num_agents, _ = est_traj.shape
    num_targets, dim = target_pos.shape
    est_unpacked = est_traj.reshape((num_steps, num_agents, num_targets, dim))
    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle(f"Animation for {graph_label} Topology", fontsize=16, color='#2a3f5f')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    agent_plot, = ax.plot(agent_pos[:, 0], agent_pos[:, 1], 'o', color='#d62728', label='Agents', markersize=8)
    target_plot, = ax.plot(target_pos[:, 0], target_pos[:, 1], 's', color='#2ca02c', label='True Targets', markersize=10)
    colors = plt.cm.viridis(np.linspace(0, 1, num_targets))
    est_scatter = [ax.plot([], [], 'o', color=colors[i], alpha=0.5, label=f'Est. Target {i+1}')[0] for i in range(num_targets)]
    def update(frame):
        for t in range(num_targets):
            est_t = est_unpacked[frame, :, t, :]
            est_scatter[t].set_data(est_t[:, 0], est_t[:, 1])
        ax.set_title(f"Iteration {frame}", color='#2a3f5f')
        return est_scatter
    ani = FuncAnimation(fig, update, frames=range(0, num_steps, 5), interval=10, blit=False, repeat=False)
    ax.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

# Aggregative cost and gradients for a single agent (not vectorized)
def make_aggregative_cost(target_pos, mix_param=0.5):
    def cost_fn(z_var, barycenter):
        # z_var and barycenter are (dim,)
        cost = mix_param * np.linalg.norm(z_var - target_pos)**2 + (1-mix_param) * np.linalg.norm(z_var - barycenter)**2
        grad_agent = 2 * (mix_param * (z_var - target_pos) + (1-mix_param) * (z_var - barycenter))
        grad_bary = -2 * (1-mix_param) * (z_var - barycenter)
        return cost, grad_agent, grad_bary
    return cost_fn

# Identity mapping for aggregative tracking, per agent
def make_identity_phi():
    def phi(z_var):
        return z_var, np.ones_like(z_var)
    return phi

# Distributed aggregative tracking (agent-wise, with per-agent cost/phi functions)
def run_aggregative_tracking(weight_matrix, state_traj, cost_fns, phi_fns, step_size, tol, max_steps):
    num_agents = weight_matrix.shape[0]
    phi_state = np.zeros_like(state_traj)
    v_state = np.zeros_like(state_traj)
    grad_norms = np.zeros(max_steps)
    cost_history = np.zeros(max_steps)
    phi_grad = np.zeros_like(state_traj[0])
    # Initial phi, cost, and gradients for each agent
    for i in range(num_agents):
        phi_state[0, i], phi_grad[i] = phi_fns[i](state_traj[0, i])
    costs = np.zeros(num_agents)
    grad_agent_0 = np.zeros_like(state_traj[0])
    v_state[0] = np.zeros_like(state_traj[0])
    for i in range(num_agents):
        costs[i], grad_agent_0[i], v_state[0, i] = cost_fns[i](state_traj[0, i], phi_state[0, i])
    cost_history[0] = np.sum(costs)
    grad = grad_agent_0 + phi_grad * np.mean(v_state[0], axis=0)
    grad_norms[0] = np.linalg.norm(grad)
    for t in range(max_steps - 1):
        phi_old = np.zeros_like(state_traj[0])
        phi_grad_old = np.zeros_like(state_traj[0])
        grad_agent_old = np.zeros_like(state_traj[0])
        grad_bary_old = np.zeros_like(state_traj[0])
        # Single loop for all per-agent computations
        for i in range(num_agents):
            phi_old[i], phi_grad_old[i] = phi_fns[i](state_traj[t, i])
            _, grad_agent_old[i], grad_bary_old[i] = cost_fns[i](state_traj[t, i], phi_state[t, i])
            # Gradient step using local and barycenter information
            state_traj[t + 1, i] = state_traj[t, i] - step_size * (grad_agent_old[i] + v_state[t, i] * phi_grad_old[i])
        phi_new = np.zeros_like(state_traj[0])
        phi_grad_new = np.zeros_like(state_traj[0])
        grad_agent_new = np.zeros_like(state_traj[0])
        grad_bary_new = np.zeros_like(state_traj[0])
        costs = np.zeros(num_agents)
        # Single loop for all per-agent computations
        for i in range(num_agents):
            phi_new[i], phi_grad_new[i] = phi_fns[i](state_traj[t + 1, i])
            phi_state[t + 1, i] = np.dot(weight_matrix[i], phi_state[t]) + phi_new[i] - phi_old[i]
            costs[i], grad_agent_new[i], grad_bary_new[i] = cost_fns[i](state_traj[t + 1, i], phi_state[t + 1, i])
            v_state[t + 1, i] = np.dot(weight_matrix[i], v_state[t]) + grad_bary_new[i] - grad_bary_old[i]
        barycenter = np.mean(phi_new, axis=0)
        grad = grad_agent_new + phi_grad_new * np.mean(grad_bary_new, axis=0)
        cost_history[t + 1] = np.sum(costs)
        grad_norms[t + 1] = np.linalg.norm(grad)
        if grad_norms[t + 1] < tol:
            print(f"Converged at step {t + 1}")
            cost_history = cost_history[:t + 2]
            grad_norms = grad_norms[:t + 2]
            state_traj = state_traj[:t + 2]
            phi_state = phi_state[:t + 2]
            break
    return cost_history, grad_norms, state_traj, phi_state

# Animate the evolution of agent and barycenter estimates
def animate_aggregative(agent_traj, target_pos, bary_traj, graph_label):
    num_steps, num_agents, _ = bary_traj.shape
    _, _, dim = agent_traj.shape
    fig, ax = plt.subplots(figsize=(8, 8))
    fig.suptitle(f"Animation for {graph_label} Topology", fontsize=16, color='#2a3f5f')
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    agent_plot, = ax.plot([], [], 'o', color='#d62728', label='Agents', markersize=8)
    target_plot, = ax.plot(target_pos[:, 0], target_pos[:, 1], 's', color='#2ca02c', label='True Targets', markersize=10)
    bary_plot, = ax.plot([], [], 'o', color='#1f77b4', alpha=0.5, label='Barycenters', markersize=8)
    true_bary_plot, = ax.plot([], [], '*', color='#ff7f0e', markersize=16, label='True Barycenter')
    def update(frame):
        if frame >= num_steps:
            return []
        agent_frame = agent_traj[frame]
        bary_frame = bary_traj[frame]
        true_bary = agent_frame.mean(axis=0)
        agent_plot.set_data(agent_frame[:, 0], agent_frame[:, 1])
        bary_plot.set_data(bary_frame[:, 0], bary_frame[:, 1])
        true_bary_plot.set_data([true_bary[0]], [true_bary[1]])
        ax.set_title(f"Iteration {frame}", color='#2a3f5f')
        return agent_plot, bary_plot, true_bary_plot
    ani = FuncAnimation(fig, update, frames=range(0, num_steps, 5), interval=50, blit=False, repeat=False)
    ax.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

# Generate points roughly on a circle, but with random perturbation
def make_circle_points(center_pt, rad, num_pts):
    cx, cy = center_pt
    points = []
    for i in range(num_pts):
        angle = 2 * np.pi * i / num_pts
        # Add a small random perturbation to the radius
        #r = rad + np.random.normal(0, rad * 0.08)
        # Add a small random perturbation to the angle
        #angle += np.random.normal(0, 0.08)
        x = cx + rad * np.cos(angle)
        y = cy + rad * np.sin(angle)
        points.append((x, y))
    return np.array(points)