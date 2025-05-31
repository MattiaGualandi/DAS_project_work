#sudo apt install ros-humble-rviz2

from launch import LaunchDescription
from launch_ros.actions import Node
import networkx as nx
import numpy as np
from ament_index_python.packages import get_package_share_directory
import os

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

N = 4
d = 2
max_iter=10
alpha=0.001

A, Adj, neigh = create_graph(N, topology="path", p_er=0.5)
# x = np.random.randint(low=0, high=100, size=N)
x = np.random.randint(low=0, high=100, size=(N, d))

package="task2"
target_locations=[[int(np.random.randint(low=0, high=10)) for _ in range(d)] for _ in range(N)]


def generate_launch_description():

    node_list = []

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
                prefix=f'xterm -fa "Monospace" -fs 10 -title "agent_{i}" -hold -e',

                #prefix=f'xterm -title "agent_{i}" -hold -e',
            )
        )
        ################################################################################
        # Visualizer node
        #
        # node_list.append(
        #     Node(
        #         package=package,
        #         namespace=f"agent_{i}",
        #         executable="generic_visualizer",
        #         parameters=[
        #             {
        #                 "id":i,
        #                 "color_agent": [1.0, 0.0, 0.0, 1.0],
        #                 "color_target":[0.0, 0.0, 1.0, 1.0],
        #                 "color_est_bar": [0.0, 1.0, 0.0, 1.0],
        #                 #color_real_bar: [0.0, 0.0, 1.0, 1.0],
        #                 "target_location":target_locations[i],
        #             }
        #         ],
        #     )
        # )

    ################################################################################
    # Reader node
    #
    node_list.append(
        Node(
            package=package,
            namespace="reader",
            executable="generic_reader",
            parameters=[
                {
                    "ids": [i for i in range(N)],
                    "max_iter":max_iter,
                }
            ],
            output="screen",
            prefix=f'xterm -fa "Monospace" -fs 10 -title "reader" -hold -e',
        )
    )

    ################################################################################
    # RVIZ main node
    #
    rviz_config_dir = get_package_share_directory(package)
    rviz_config_file = os.path.join(rviz_config_dir, "rviz_config.rviz")

    # node_list.append(
    #     Node(
    #         package="rviz2",
    #         executable="rviz2",
    #         arguments=["-d", rviz_config_file],
    #     )
    # )

    return LaunchDescription(node_list)