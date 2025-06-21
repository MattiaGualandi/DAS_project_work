import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray as MsgFloat
import os
import json
import numpy as np

class Reader(Node):
    STATE_DIM = 2 # Assuming the state dimension is 2 (x, y)

    def __init__(self):
        super().__init__(
            "reader",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True
        )

        self.agent_ids = self.get_parameter("ids").value
        self.max_iters = self.get_parameter("max_iter").value
        self.num_agents = len(self.agent_ids)

        # Initialization of history dictionary
        self.history = {
            i: {"z": [], "s": [], "v": []} for i in self.agent_ids
        }

        self.finished_agents = set()
        self.finished = False

        for agent_id in self.agent_ids:
            self.create_subscription(
                MsgFloat,
                f"/topic_{agent_id}",
                self.listener_callback,
                10
            )

    def listener_callback(self, msg):
        
        i, k, z_i, s_i, v_i = self.read_data(msg)

        self.history[i]["z"].append(z_i.tolist())
        self.history[i]["s"].append(s_i.tolist())
        self.history[i]["v"].append(v_i.tolist())

        if k == self.max_iters - 1:
            if i not in self.finished_agents:
                self.finished_agents.add(i)
                self.get_logger().info(f"Agent {i} finished")

        if len(self.finished_agents) == self.num_agents:
            self.save_to_file()
            self.get_logger().info("All agents reached max_iter. Requesting shutdown.")
            self.finished = True

    def save_to_file(self, filename="aggregated_data.json"):
        path = os.path.join(os.getcwd(), filename)
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        self.get_logger().info(f"Data saved to {path}")
    
    def read_data(self, msg):
        data= msg.data
        i = int(data[0])
        k = int(data[1])
        d = self.STATE_DIM

        z = data[2 : 2 + d]
        s = data[2 + d : 2 + 2*d]
        v = data[2 + 2*d : 2 + 3*d]
        return i, k, z, s, v
def main():
    rclpy.init()
    reader = Reader()
    try:
        while rclpy.ok() and not reader.finished:
            rclpy.spin_once(reader, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        print("Shutting down reader cleanly...")
        reader.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()