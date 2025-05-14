
from launch import LaunchDescription
from launch_ros.actions import Node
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

N = 4
#d = 2
G = nx.erdos_renyi_graph(N, 0.7)
A, Adj, neigh = create_graph(N, topology="erdos", p_er=0.7)
x = np.random.randint(low=0, high=10, size=N)


def generate_launch_description():

    node_list = []
    for i in range(N):
        node_list.append(
            Node(
                package="distributed_algs",
                namespace=f"agent_{i}",
                executable="generic_agent",
                parameters=[{
                    "id": i,
                    "neighbors": neigh[i],
                    "adj_matrix": [float(Adj[i, j]) for j in range(N)],
                    "target_location": int(np.random.randint(N)),
                    "xzero": int(x[i])
                }],
                output="screen",
                prefix=f'xterm -title "agent_{i}" -hold -e',
            )
        )
    return LaunchDescription(node_list)
