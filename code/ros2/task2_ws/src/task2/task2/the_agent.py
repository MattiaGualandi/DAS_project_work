import rclpy
from rclpy.node import Node
from time import sleep
from std_msgs.msg import Float64MultiArray as MsgFloat
import numpy as np
from task2.globals import COMUNICATION_RATE as CR
from task2.utils_ros2 import aggregative_cost_fcn, phi

class TheAgent(Node):
    def __init__(self):
        super().__init__(
            "parametric_agent",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True 
        )
        self.agent_id = self.get_parameter("id").value
        self.neighbors = self.get_parameter("neighbors").value
        self.neighbors.append(int(self.agent_id))

        self.neighbors_weights = self.get_parameter("adj_matrix").value
        self.target_location = self.get_parameter("target_location").value
        self.z0 = self.get_parameter("xzero").value
        self.max_iters = self.get_parameter("max_iter").value
        self.alpha= self.get_parameter("alpha").value
        self.gamma = self.get_parameter("gamma").value

        # Importing cost function
        self.agg_cost_fcn = aggregative_cost_fcn(np.array(self.target_location), self.gamma)
        self.phi = phi

        self.k = 0 # time-stamp parameter, alias, actual istant of time
        self.finished = False

    
        print(f"Agent {self.agent_id} is ready")
        print(f"My neighbors are: {self.neighbors}")
        print(f"My starting state is: {self.get_parameter('xzero').value}")
        print(f"My target location is: {self.target_location}")

        # Creating the publisher (to send data to the neighbors)
        # There is a topic for each agent, named "/topic_{agent_id}"
        # Also, the maximum number of messages that can be stored in the pub-queue is 10
        # Notice: as soon as new data is published, all currently active subscribers are notified with that data
        self.pub = self.create_publisher(MsgFloat, f"/topic_{self.agent_id}", 10)

        # Create a one-shot timer to run a function once after spinning starts
        self.startup_timer = self.create_timer(CR, self.timer_callback)

        # Creating the subscribers (to receive data from all the neighbors)
        # Subscribing to the topic associated to each neighbor, named "/topic_{neighbor_id}"
        # The used callback function is listener_callback
        # The maximum number of un-elaborated messages that can be stored in the sub-queue is 10
        # Notice: as soon as new data is published in the topic, the callback function of all related subscribers is called
        
        for j in self.neighbors:
            self.create_subscription(
                MsgFloat,
                f"/topic_{j}",
                self.listener_callback,
                10
            )
        
        # Defining the received_data dictionary:
        # keys are the neighbors indexes, values are empty (for now) lists
        self.received_data = {j: [] for j in self.neighbors}

    def listener_callback(self, msg):
        # Receiving some data (first getting sender agent id, then, saving the data)
        j = int(msg.data[0]) # Getting sender agent id
        msg_j = msg.data[1:] # A couple of data, the time-stamp and the value: [k, value]
        self.received_data[j].append(msg_j)

    def timer_callback(self):
        if self.k == 0:
            # First istant of time for the current agent (initialization code)
            msg = MsgFloat()
            self.z_i = np.array(self.z0)
            self.s_i = self.phi(self.z_i)[0]
            self.v_i = self.agg_cost_fcn(self.z_i, self.s_i)[2]
            msg.data = np.concatenate((
            [float(self.agent_id), float(self.k)],
            self.z_i,
            self.s_i,
            self.v_i
            )).tolist()

            self.pub.publish(msg)
            self.k += 1

        else:
            time_stamps = [self.received_data[j][0][0] == self.k - 1 if (len(self.received_data[j]) > 0) else False for j in self.neighbors]

            if all(time_stamps):
                self.gradient_tracking()
                self.time_stamps = {j: False for j in self.neighbors}
                self.k += 1
                if self.k > self.max_iters - 1 :
                    print("Maximum iteration reached. Shutting down!")
                    self.finished = True

    def gradient_tracking(self):
        # This function is called when all the neighbors have sent their data
        # It computes the new value of the agent, based on the received data
        # and the current state of the agent
        
        # Note: this function is called only if all the neighbors have sent their data
        # at the same time-stamp (k-1)
        d = len(self.z_i)  # Dimension of the state vector

        z_old = self.z_i.copy()
        s_old = self.s_i.copy()
        v_old = self.v_i.copy()
        s_j_sum = np.zeros((d,), dtype=float)
        v_j_sum = np.zeros((d,), dtype=float)
        
        for j in self.neighbors:
            data = self.received_data[j].pop(0)
            z_j = np.array(data[1 : 1+d])
            s_j = np.array(data[1+d : 1+2*d])
            v_j = np.array(data[1+2*d : 1+3*d])
            
            s_j_sum += self.neighbors_weights[j] * s_j
            v_j_sum += self.neighbors_weights[j] * v_j

        _ , grad_z_old, grad_s_old=self.agg_cost_fcn(z_old, s_old)
        phi_old, grad_phi_old=self.phi(z_old)

        self.z_i = z_old - self.alpha * (grad_z_old + grad_phi_old*v_old)
        phi_new, _=self.phi(self.z_i)
        self.s_i = s_j_sum + phi_new - phi_old

        _ , grad_z_new, grad_s_new=self.agg_cost_fcn(self.z_i, self.s_i)
        self.v_i = v_j_sum + grad_s_new - grad_s_old

        msg = MsgFloat()
        print(f"Agent {self.agent_id} at time {self.k} estimates baricenter at {self.s_i}")

        msg.data = np.concatenate((
        [float(self.agent_id), float(self.k)],
        self.z_i,
        self.s_i,
        self.v_i
        )).tolist()

        self.pub.publish(msg)
        print(f"Agent {self.agent_id} at time {self.k} estimates baricenter at {self.s_i}")

def main():
    rclpy.init()
    anAgent = TheAgent()
    sleep(1)
    try:
        while rclpy.ok() and not anAgent.finished:
            rclpy.spin_once(anAgent, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        print("Shutting down agent cleanly...")
        anAgent.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()