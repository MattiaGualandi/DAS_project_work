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
        
        # Creating the subscribers
        for j in self.agent_ids:
            self.create_subscription(
                MsgFloat,
                f"/topic_{j}",
                self.listener_callback,
                10
            )

    def listener_callback(self, msg):
        # Receiving some data (first getting sender agent id, then, saving the data)
        d=2
        i= int(msg.data[0])

        z_i = np.array(msg.data[2 : 2+d])
        s_i = np.array(msg.data[2+d : 2+2*d])
        v_i = np.array(msg.data[2+2*d : 2+3*d])

        # Save the data in the history
        self.history[i]["z"].append([float(z_i[j]) for j in range(d)])
        self.history[i]["s"].append([float(s_i[j]) for j in range(d)])
        self.history[i]["v"].append([float(v_i[j]) for j in range(d)])

        print(len(self.history[i]["z"]), len(self.history[i]["s"]), len(self.history[i]["v"]))

    def save_to_file(self, filename="aggregated_data.json"):
        path = os.path.join(os.getcwd(), filename)
        try:
            with open(path, "w") as f:
                json.dump(self.history, f, indent=2)
            self.get_logger().info(f"Data saved to {path}")
        except Exception as e:
            self.get_logger().error(f"JSON dump failed: {e}")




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
