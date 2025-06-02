#sudo apt install ros-humble-rviz2

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import numpy as np
import os
import sys
sys.path.append(os.getcwd())
from utils import create_graph, generate_circle_points

Pippo=False  # Set to True to launch agents, False for visualizer Cambia nel setup.py

N = 2
d = 2
max_iter = 10
alpha = 0.05

A, Adj, neigh = create_graph(N, topology="path", p_er=0.5)
x = np.random.randint(low=0, high=50, size=(N, d))

package="task2"
#target_locations=[[int(np.random.randint(low=0, high=10)) for _ in range(d)] for _ in range(N)]
target_locations = generate_circle_points(center=(0,0), radius=50, n_points=N)
flat_target_locations = [int(val) for sublist in target_locations for val in sublist]


def generate_launch_description():

    node_list = []

    if Pippo==True:
        for i in range(N):
            # Launch agents
            #
            node_list.append(
                Node(
                    package=package,
                    namespace=f"agent_{i}",
                    executable="generic_agent",
                    parameters=[{
                        "id": i,
                        "neighbors": neigh[i],
                        "adj_matrix": [float(Adj[i, j]) for j in range(N)],
                        "target_location":target_locations[i],
                        "xzero": [int(x[i][j]) for j in range(d)],
                        "max_iter":max_iter,
                        "alpha": alpha,
                    }],
                    output="screen",
                    prefix=f'xterm -fa "Monospace" -fs 10 -title "Agent_{i}" -hold -e',
                )
            )

            ################################################################################
        # Reader node
        
        node_list.append(
            Node(
                package=package,
                namespace="reader",
                executable="generic_reader",
                parameters=[
                    {
                        "ids": [i for i in range(N)],
                        "max_iter": int(max_iter),
                    }
                ],
                output="screen",
                prefix=f'xterm -fa "Monospace" -fs 10 -title "Reader" -e',
            )
        )
    else:

        ################################################################################
        # Visualizer node
        
        node_list.append(
            Node(
                package=package,
                namespace="visualizer",
                executable="generic_visualizer",
                parameters=[
                    {
                        "ids": [i for i in range(N)],
                        "max_iter": max_iter,
                        "color_agent": [1.0, 0.0, 0.0, 1.0], # red
                        "color_target":[0.0, 0.0, 1.0, 1.0], # blue
                        "color_est_bar": [0.0, 1.0, 0.0, 1.0], # green
                        "color_real_bar": [1.0, 1.0, 1.0, 1.0], # white
                        "target_location": flat_target_locations,
                    }
                ],
                output="screen",
                prefix=f"""xterm -fa "Monospace" -fs 10 -title "Visualizer" -e bash -c 'exec "$0" "$@"'""",

            )
        )


        ################################################################################
        # RVIZ main node
        #
        rviz_config_dir = get_package_share_directory(package)
        rviz_config_file = os.path.join(rviz_config_dir, "rviz_config.rviz")

        node_list.append(
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", rviz_config_file],
            )
        )

    return LaunchDescription(node_list)