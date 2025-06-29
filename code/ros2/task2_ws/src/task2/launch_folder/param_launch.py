from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import numpy as np
import os
from task2.utils_ros2 import create_graph
from task2.globals import N, D, MAX_ITER, ALPHA, GAMMA, TARGET_LOCATIONS

np.random.seed(0)  # For reproducibility

package = "task2"

# Static parameters
N = N
d = D
max_iter = MAX_ITER
alpha = ALPHA
gamma = GAMMA

# Collision avoidance parameters
collision_avoidance = True
d_safety = 8

# Create communication graph
if collision_avoidance:
    A, Adj, neigh = create_graph(N, topology = "erdos", p_er = 1.0)
else:
    A, Adj, neigh = create_graph(N, topology = "erdos", p_er = 0.5) # Graph type can be "erdos", "cycle", "path", or "star"

# Generate random initial positions
x = np.random.randint(low=0, high=50, size=(N, d))

# Generate target locations
target_locations = TARGET_LOCATIONS
flat_target_locations = [int(val) for sublist in target_locations for val in sublist] # Flatten the list of target locations for input to the visualizer

def launch_setup(context, *args, **kwargs):
    mode = LaunchConfiguration("mode").perform(context)
    node_list = []

    if mode == "agents":
        # Launch agents
        for i in range(N):
            node_list.append(
                Node(
                    package=package,
                    namespace=f"agent_{i}",
                    executable="generic_agent",
                    parameters=[{
                        "id": i,
                        "neighbors": neigh[i],
                        "adj_matrix": [float(Adj[i, j]) for j in range(N)],
                        "target_location": target_locations[i],
                        "xzero": [int(x[i][j]) for j in range(d)],
                        "max_iter": max_iter,
                        "alpha": alpha,
                        "gamma": gamma,
                        "collision_avoidance": collision_avoidance,
                        "d_safe": d_safety,
                    }],
                    output="screen",
                    prefix=f"""xterm -fa "Monospace" -fs 10 -title "Agent_{i}" -e bash -c 'exec "$0" "$@"'""",
                )
            )

        # Launch reader
        node_list.append(
            Node(
                package=package,
                namespace="reader",
                executable="generic_reader",
                parameters=[{
                    "ids": list(range(N)),
                    "max_iter": max_iter,
                }],
                output="screen",
                prefix=f"""xterm -hold -fa "Monospace" -fs 10 -title "Reader" -e bash -c 'exec "$0" "$@"'""",
            )
        )

    elif mode == "visualizer":
        # Launch visualizer
        node_list.append(
            Node(
                package=package,
                namespace="visualizer",
                executable="generic_visualizer",
                parameters=[{
                    "ids": list(range(N)),
                    "max_iter": max_iter,
                    "color_agent": [1.0, 0.0, 0.0, 1.0],      # Red color for agents
                    "color_target": [0.0, 1.0, 0.0, 1.0],     # Green color for targets
                    "color_est_bar": [0.0, 0.0, 1.0, 1.0],    # Blue color for estimated barycenter
                    "color_real_bar": [1.0, 1.0, 0.0, 1.0],   # Yellow color for real barycenter
                    "target_location": flat_target_locations,
                }],
                output="screen",
                prefix=f"""xterm -fa "Monospace" -fs 10 -title "Visualizer" -hold -e""", #bash -c 'exec "$0" "$@"'""",
            )
        )

        # Launch RViz
        rviz_config_dir = get_package_share_directory(package)
        rviz_config_file = os.path.join(rviz_config_dir, "rviz_config.rviz")

        node_list.append(
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", rviz_config_file],
            )
        )

    else:
        raise ValueError(f"Invalid mode: {mode}. Use 'agents' or 'visualizer'.")

    return node_list

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'mode',
            default_value='agents',
            description='Launch mode: agents or visualizer'
        ),
        OpaqueFunction(function=launch_setup)
    ])
