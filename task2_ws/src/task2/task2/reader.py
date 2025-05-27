import rclpy
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray as MsgFloat
from collections import defaultdict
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

        # Parametri: lista di ID agenti da ascoltare
        self.agent_ids = self.get_parameter("ids").value

        
        self.history =  {i : {"z":[],
                              "s":[],
                              "v":[]
                              } for i in self.agent_ids}
        
        # Creating the timer (to make recurrent in time the agent behavior)
        self.timer = self.create_timer(1, self.timer_callback)

        # Creating the subscribers
        for j in self.agent_ids:
            self.create_subscription(
                MsgFloat,
                f"/topic_{j}",
                self.listener_callback,
                10
            )
        
        # Defining the received_data dictionary:
        self.received_data = {j: [] for j in self.agent_ids}

    def listener_callback(self, msg):
        # Receiving some data (first getting sender agent id, then, saving the data)
        j = int(msg.data[0]) # Getting sender agent id
        msg_j = msg.data[1:] # A couple of data, the time-stamp and the value: [k, value]
        self.received_data[j].append(msg_j)

    def timer_callback(self):
        d=2
        for i in self.agent_ids:
            if self.received_data[i]:
                data = self.received_data[i].pop(0)
                z_i = np.array(data[1 : 1+d])
                s_i = np.array(data[1+d : 1+2*d])
                v_i = np.array(data[1+2*d : 1+3*d])
                
                # Save the data in the history
                self.history[i]["z"].append([float(z_i[i]) for i in range(d)])
                self.history[i]["s"].append([float(s_i[i]) for i in range(d)])
                self.history[i]["v"].append([float(v_i[i]) for i in range(d)])

    def save_to_file(self, filename="aggregated_data.json"):
        path = os.path.join(os.getcwd(), filename)
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        self.get_logger().info(f"Data saved to {path}")


def main(args=None):
    rclpy.init()
    aReader = Reader()

    try:
        rclpy.spin(aReader)
    except KeyboardInterrupt:
        aReader.get_logger().info("Interrupted, saving data...")
        
    finally:
        aReader.save_to_file()
        aReader.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
