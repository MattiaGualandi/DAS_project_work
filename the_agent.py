import rclpy
from rclpy.node import Node
from time import sleep
from std_msgs.msg import Float32MultiArray as MsgFloat

class TheAgent(Node):
    def __init__(self):
        super().__init__(
            "parametric_agent",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True 
        )
        self.agent_id = self.get_parameter("id").value
        self.neighbors = self.get_parameter("neighbors").value
        self.neighbors_weights = self.get_parameter("adj_matrix").value
        self.target_location = self.get_parameter("target_location").value
        self.z0 = self.get_parameter("xzero").value
        self.k = 0 # time-stamp parameter, alias, actual istant of time
        self.alpha = 0.001
        self.max_iters = 1000
        
        print(f"Agent {self.agent_id} is ready")
        print(f"My neighbors are: {self.neighbors}")
        print(f"My starting state is: {self.get_parameter('xzero').value}")
        print(f"My neighbors weights are: {self.neighbors_weights}")

        # Creating the publisher (to send data to the neighbors)
        # There is a topic for each agent, named "/topic_{agent_id}"
        # Also, the maximum number of messages that can be stored in the pub-queue is 10
        # Notice: as soon as new data is published, all currently active subscribers are notified with that data
        self.pub = self.create_publisher(MsgFloat, f"/topic_{self.agent_id}", 10)

        # Creating the timer (to make recurrent in time the agent behavior)
        self.timer = self.create_timer(1, self.timer_callback)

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
            self.z_i = self.z0
            self.s_i = self.phi(self.z_i)[1]
            self.v_i = self.compute_gradient(self.z_i, self.s_i)[1]
            msg.data = [float(self.agent_id), float(self.k), float(self.s_i), float(self.v_i)]
            self.pub.publish(msg)
            self.k += 1
        else:
            # Waiting for all the neighbors to send their data in association to the same istant of time
            # self.received_data[j][0][0] is the time-stamp of the first (alias oldtest, still non popped) data received from the j-th neighbor
            # self.received_data[j][0][1] is the related value
            time_stamps = [
                self.k - 1 == self.received_data[j][0] for j in self.neighbors
            ]
            if all(time_stamps):
                z_old = self.z_i
                s_old = self.s_i
                v_old = self.v_i
                s_j_sum = 0
                v_j_sum = 0
                
                for j in self.neighbors:
                    (_, s_j, v_j) = self.received_data[j].pop(0)
                    print('j', j)
                    print(f'weights for agent {j}',self.neighbors_weights[j])
                    print(s_j, v_j)
                    s_j_sum += self.neighbors_weights[j] * s_j
                    v_j_sum += self.neighbors_weights[j] * v_j
                self.z_i = z_old - self.alpha * (self.compute_gradient(z_old, s_old)[0] + self.phi(z_old)[0]*v_old)
                self.s_i = s_j_sum + self.phi(self.z_i)[1] - self.phi(z_old)[1]
                self.v_i = v_j_sum + self.compute_gradient(self.z_i, self.s_i)[1] - self.compute_gradient(z_old, s_old)[1]
                
                msg = MsgFloat()
                msg.data = [float(self.agent_id), float(self.k), float(self.s_i), float(self.v_i)]
                self.pub.publish(msg)
                print(f"Agent {self.agent_id} at time {self.k} has value {self.s_i}")
                self.k += 1

                if self.k > self.max_iters:
                    print("Maximum iteration reached. Shutting down!")
                    self.destroy_node()

    def compute_gradient(self, z_i, s_i):
        grads_z = 2 * (0.5 * (z_i - self.target_location) + 0.5 * (z_i - s_i))
        grads_s = -2 * 0.5 * (z_i - s_i) 
        return grads_z, grads_s
    
    def phi(self, z):
        vals = z
        grad = 1
        return vals, grad

def main():
    rclpy.init()
    anAgent = TheAgent()
    sleep(1)
    rclpy.spin(anAgent)
    anAgent.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()