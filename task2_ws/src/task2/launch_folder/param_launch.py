#sudo apt install ros-humble-rviz2

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
import os
import numpy as np
import math
# from utils.py import create_graph

import networkx as nx
import numpy as np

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

def generate_circle_points(center, radius, n_points):
    cx, cy = center
    return np.array([
        (cx + radius * math.cos(2 * math.pi * i / n_points),
         cy + radius * math.sin(2 * math.pi * i / n_points))
        for i in range(n_points)
    ]).tolist()


Pippo=False  # Set to True to launch agents, False for visualizer Cambia nel setup.py

N = 2
d = 2
max_iter = 80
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
                prefix=f'xterm -fa "Monospace" -fs 10 -title "Visualizer" -hold -e',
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