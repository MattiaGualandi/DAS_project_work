# Task 2.1– Distributed aggregative optimization
import numpy as np
np.random.seed(0)
from utils import make_target_points, make_aggregative_cost, make_aggregative_cost_collision_avoidance, build_custom_graph, run_aggregative_tracking, plot_all_losses_and_gradients, animate_aggregative

# === Problem Setup ===
# Set simulation parameters for distributed aggregative optimization
num_agents = 20
state_dim = 2
convergence_tol = 1e-7
max_iterations = 20000
step_size = 0.003
gamma = 0.5
collision_avoidance = True
d_safety = 0.05  # Safe distance for collision avoidance
sensing_graph = False  # Use sensing graph for collision avoidance
comm_radius = 0.3

# Generate target positions in a circular formation
#When random=False, the targets are placed in a circle
#When random=True, the targets are placed randomly
target_positions = make_target_points(num_agents,d=state_dim, random=False)

# Create aggregative cost function for each agent
#cost_fns = make_aggregative_cost(target_positions, gamma)

# Define the types of graphs to simulate
graph_types = ['erdos', 'cycle']#, 'path', 'star']

results_cost = {}
results_gradient = {}
results_z = {}
results_s = {}

# === Run Aggregative Tracking for Each Graph Topology ===
if collision_avoidance:
    print("Collision avoidance is enabled.")

for graph_type in graph_types:
    # Initialize agent state trajectories
    z_traj = np.zeros((max_iterations, num_agents, state_dim))          # Trajectory of z values for all agents
    z_traj[0] = np.random.rand(num_agents, state_dim)                   # Random initialization of z
    cost_hist = np.zeros(max_iterations)                                 # Allocate cost history for all iterations
    grad_hist = np.zeros(max_iterations)

    if sensing_graph:
        print(f"Running Aggregative Tracking on sensing graph...no topology considered")
        graph_type = 'sensing'
        graph_types= [graph_type]

        # Execute the aggregative tracking algorithm
        cost_hist, grad_hist, z_traj, s_traj = run_aggregative_tracking(graph_type = graph_type,
                                                                        z = z_traj, 
                                                                        targets_pos = target_positions, 
                                                                        alpha = step_size, 
                                                                        eps = convergence_tol,
                                                                        maxIters = max_iterations,
                                                                        balance_param = gamma,
                                                                        collision_avoidance = collision_avoidance,
                                                                        d_safe = d_safety,
                                                                        sensing_graph=sensing_graph,
                                                                        communication_radius=comm_radius
                                                                        )
        
        results_cost[graph_type] = cost_hist
        results_gradient[graph_type] = grad_hist
        results_z[graph_type] = z_traj
        results_s[graph_type] = s_traj

        break

    # Execute the aggregative tracking algorithm
    cost_hist, grad_hist, z_traj, s_traj = run_aggregative_tracking(graph_type = graph_type,
                                                                    z = z_traj, 
                                                                    targets_pos = target_positions, 
                                                                    alpha = step_size, 
                                                                    eps = convergence_tol,
                                                                    maxIters = max_iterations,
                                                                    balance_param = gamma,
                                                                    collision_avoidance = collision_avoidance,
                                                                    d_safe = d_safety,
                                                                    sensing_graph=sensing_graph,
                                                                    communication_radius=comm_radius
                                                                    )

    if cost_hist is None or grad_hist is None or z_traj is None or s_traj is None:
        continue
    
    # Store the results for analysis
    results_cost[graph_type] = cost_hist
    results_gradient[graph_type] = grad_hist
    results_z[graph_type] = z_traj
    results_s[graph_type] = s_traj

# === Plot Results for all Topologies ===
plot_all_losses_and_gradients(results_cost, results_gradient, graph_types)  
    
# Animate the evolution of the agents' states
for graph_type in results_z.keys():
    animate_aggregative(results_z[graph_type], target_positions, results_s[graph_type], graph_type)
# for graph_type in graph_types:
#     animate_aggregative(results_z[graph_type], target_positions, results_s[graph_type], graph_type)