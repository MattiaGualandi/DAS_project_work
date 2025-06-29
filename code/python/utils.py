import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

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

# Distributed gradient tracking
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
    print("Plotting results for all topologies")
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
    axes[0].set_ylabel("Cost")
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

# Localization cost and gradient for a single agent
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

# Generate points on a circle or randomly
def make_target_points(num_pts, d, center_pt=(0, 0), rad=1, random=True):
    if random:
        points = np.random.uniform(low=-1.0, high=1.0, size=(num_pts, d))
    elif not random:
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

def make_aggregative_cost_collision_avoidance(adj, target_pos, balance_param=0.5, d_safe=0.05, kappa=0.002):
    def cost_fn(z_var, barycenter):        
        # agregative terms
        diff_target = z_var - target_pos
        diff_bary = z_var - barycenter
        target_cost = np.linalg.norm(diff_target) ** 2
        bary_cost = np.linalg.norm(diff_bary) ** 2

        avoid_cost = 0.0
        avoid_grad_all = np.zeros_like(z_var)
        for i, z_i in enumerate(z_var):
            # print('neighbors adj', adj[i] == 1)
            # print('z_var is ', z_var)
            # print('z_var shape is', z_var.shape)
            i_distances = z_i - z_var[adj[i] == 1]
            dist_sq = np.linalg.norm(i_distances, axis=1)**2
            avoid_cost += -np.log(dist_sq - d_safe**2)

            grad_avoid = (-2 * kappa * i_distances) * (1 / (dist_sq - d_safe**2)).reshape(-1, 1)
            grad_avoid_sum = np.sum(grad_avoid, axis=0)
            avoid_grad_all[i] = grad_avoid_sum

        #print('avoid_cost shape is ', avoid_cost.shape)
        # print('target_cost shape is ', target_cost.shape)
        # print('bary_cost shape is ', bary_cost.shape)

        # Total cost
        cost = balance_param * target_cost + (1 - balance_param) * bary_cost + kappa * np.sum(avoid_cost)

        # total gradient
        grad_agent = 2 * balance_param * diff_target + 2 * (1 - balance_param) * diff_bary + avoid_grad_all

        grad_bary = -2 * (1 - balance_param) * diff_bary

        return cost, grad_agent, grad_bary

    return cost_fn

# Compute dynamic adjacency matrix based on communication radius (for collision avoidance case in task 2.2)
def compute_dynamic_adjacency_and_weights(z, comm_radius = 0.1):
    # print('z shape inside dynmic update', z.shape)
    N = z.shape[0]
    adjacency = np.zeros((N, N), dtype=int)
    for i in range(N):
        for j in range(N):
            if i != j and np.linalg.norm(z[i] - z[j]) < comm_radius:
                adjacency[i, j] = 1
    # Metropolis weights
    weighted_adj = np.zeros((N, N))
    degrees = adjacency.sum(axis=1)
    for i in range(N):
        for j in range(N):
            if adjacency[i, j]:
                weighted_adj[i, j] = 1 / (1 + max(degrees[i], degrees[j]))
        weighted_adj[i, i] = 1 - np.sum(weighted_adj[i])
    return adjacency, weighted_adj

def get_sensed_parameters(z, target_position, collision_avoidance, comm_radius = 0.1):
    adj, A = compute_dynamic_adjacency_and_weights(z, comm_radius=comm_radius)
    if collision_avoidance:
        cost_fcns = make_aggregative_cost_collision_avoidance(adj, target_position, balance_param=0.5, d_safe=0.05, kappa=0.002)
    else:
        cost_fcns = make_aggregative_cost(target_position)
    return A, cost_fcns

# Identity mapping for aggregative tracking, per agent
def phi(z_var):
    return z_var, np.ones_like(z_var)

# Distributed aggregative tracking
def initialize_aggregative_states(z0, cost_fcns):
    s0, phi_grad = phi(z0)                     # Initialize s with the contribution of z[0] to sigma estimate
    costs, grad_z_0, v0 = cost_fcns(z0, s0)     # Initialize cost and v with the gradient respect to sigma of the cost function at z[0] and s[0]
    return s0, v0, costs, phi_grad, grad_z_0

def compute_cost_grad_distr(costs, grad_zk, phi_grad, vk):
    cost_distributed_k = np.sum(costs)             # Cost as the sum of the local costs
    gradient = grad_zk + phi_grad * vk             # Gradient for the first iteration
    gradient_norm_k = np.linalg.norm(gradient)
    return cost_distributed_k, gradient_norm_k

def compute_cost_grad_centr(phi_k, cost_fcns,z_k, phi_grad):
    sigma = np.mean(phi_k, axis=0)             # Actual Baricenter at iteration 0
    costs, cost_grad_z_centr, cost_grad_sigma_centr = cost_fcns(z_k, sigma)                # Compute centralized cost and gradients
    cost_centralized_k = np.sum(costs)             # Cost as the sum of the local costs
    gradient = cost_grad_z_centr + phi_grad*np.mean(cost_grad_sigma_centr, axis=0)    # Centralized gradient for the first iteration
    gradient_norm_k = np.linalg.norm(gradient)     # Norm of the gradient
    return cost_centralized_k, gradient_norm_k

def update_aggregative_states(A, z_k, s_k, v_k, cost_fcns, alpha):
    phi_old, phi_grad_old = phi(z_k)
    _, cost_grad_z_old, cost_grad_sigma_old = cost_fcns(z_k, s_k)
    
    z_k_1 = z_k - alpha * (cost_grad_z_old + v_k*phi_grad_old)
    phi_new, phi_grad_new = phi(z_k_1)
    s_k_1 = A @ s_k + phi_new - phi_old
    cost_new, cost_grad_z_new, cost_grad_sigma_new = cost_fcns(z_k_1, s_k_1)
    v_k_1 = A @ v_k + cost_grad_sigma_new - cost_grad_sigma_old

    return z_k_1, s_k_1, v_k_1, phi_new, phi_grad_new, cost_new, cost_grad_z_new

def run_aggregative_tracking(graph_type, z, targets_pos, alpha, eps, maxIters, balance_param = 0.5, collision_avoidance=False, d_safe=0.05, sensing_graph=False, communication_radius = 0.1):
    s = np.zeros_like(z)
    v = np.zeros_like(z)   
    gradient_norm_history = np.zeros(maxIters)
    cost_history = np.zeros(maxIters)
    if sensing_graph:
        weighted_adj, cost_fcns = get_sensed_parameters(z[0], targets_pos, collision_avoidance, comm_radius=communication_radius)
    else:
        N = z.shape[1]
        if collision_avoidance:
            if graph_type != "erdos":
                print("Collision avoidance is only supported with Erdos-Renyi graph type. Using Erdos-Renyi with high probability for collision avoidance.")
                return None, None, None, None
            # Build a connected graph with collision avoidance, use Erdos-Renyi with high probability for collision avoidance
            adj, weighted_adj = build_custom_graph(num_nodes=N, graph_type=graph_type, probability_erdos=1.0)
            cost_fcns = make_aggregative_cost_collision_avoidance(adj=adj, target_pos=targets_pos, balance_param=balance_param, d_safe=d_safe, kappa=0.002)
        else:
            # Build a connected graph without collision avoidance
            adj, weighted_adj = build_custom_graph(num_nodes=N, graph_type=graph_type, probability_erdos=0.5)
            cost_fcns = make_aggregative_cost(target_pos=targets_pos, balance_param=balance_param)

    s[0], v[0], costs, phi_grad, grad_z_0 = initialize_aggregative_states(z[0], cost_fcns)
    #cost_history[0], gradient_norm_history[0] = compute_cost_grad_distr(costs, grad_z_0, phi_grad, v[0])
    cost_history[0], gradient_norm_history[0] = compute_cost_grad_centr(s[0], cost_fcns, z[0], phi_grad)

    for k in range(maxIters - 1):
        # Update z, s, v, phi, cost and grad
        #z[k+1], s[k+1], v[k+1], phi_new, phi_grad_new, cost_new, cost_grad_z_new = update_aggregative_states(A, z[k], s[k], v[k], cost_fcns, alpha, d_safe=0.05, kappa=0.001, epsilon=1e-3)

        z[k + 1], s[k + 1], v[k + 1], phi_new, phi_grad_new, cost_new, cost_grad_z_new = update_aggregative_states(weighted_adj, z[k], s[k], v[k], cost_fcns, alpha)

        if sensing_graph:
            weighted_adj, cost_fcns = get_sensed_parameters(z[k+1], targets_pos, collision_avoidance, comm_radius=communication_radius)

        #cost_history[k + 1], gradient_norm_history[k + 1] = compute_cost_grad_distr(cost_new, cost_grad_z_new, phi_grad_new, v[k + 1])
        cost_history[k + 1], gradient_norm_history[k + 1] = compute_cost_grad_centr(s[k + 1], cost_fcns, z[k + 1], phi_grad_new)

        if gradient_norm_history[k + 1] < eps:
            print(f"Converged at iteration {k + 1}")
            cost_history = cost_history[:k + 2]
            gradient_norm_history = gradient_norm_history[:k + 2]
            z = z[:k + 2]
            s = s[:k + 2]
            break

    return cost_history, gradient_norm_history, z, s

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