import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray as MsgFloat
import os
import json
import numpy as np

class Reader(Node):
    def __init__(self):
        super().__init__(
            "reader",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True 
        )

        self.agent_ids = self.get_parameter("ids").value
        self.max_iters = self.get_parameter("max_iter").value

        self.history = {i: {"z": [], "s": [], "v": []} for i in self.agent_ids}

        self.finished_agents = set()
        self.finished = False

        for j in self.agent_ids:
            self.create_subscription(
                MsgFloat,
                f"/topic_{j}",
                self.listener_callback,
                10
            )

    def listener_callback(self, msg):
        d = 2
        i = int(msg.data[0])
        k = int(msg.data[1])

        z_i = np.array(msg.data[2 : 2 + d])
        s_i = np.array(msg.data[2 + d : 2 + 2*d])
        v_i = np.array(msg.data[2 + 2*d : 2 + 3*d])

        self.history[i]["z"].append(z_i.tolist())
        self.history[i]["s"].append(s_i.tolist())
        self.history[i]["v"].append(v_i.tolist())

        if k == self.max_iters-1:
            self.finished_agents.add(i)
            self.get_logger().info(f"Agent {i} finished")

        if len(self.finished_agents) == len(self.agent_ids):
            self.save_to_file()
            self.get_logger().info("All agents reached max_iter. Requesting shutdown.")
            self.finished = True

    def save_to_file(self, filename="aggregated_data.json"):
        path = os.path.join(os.getcwd(), filename)
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        self.get_logger().info(f"Data saved to {path}")

def main(args=None):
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
