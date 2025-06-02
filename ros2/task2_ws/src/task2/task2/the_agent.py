import rclpy
from rclpy.node import Node
from time import sleep
from std_msgs.msg import Float32MultiArray as MsgFloat
import numpy as np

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
        d = len(self.z0)

        if self.k == 0:
            # First istant of time for the current agent (initialization code)
            msg = MsgFloat()
            self.z_i = self.z0
            self.s_i = self.phi(self.z_i)[0]
            self.v_i = self.compute_gradient(self.z_i, self.s_i)[1]
            #msg.data = [float(self.agent_id), float(self.k), [float(self.z_i[j]) for j in range(len(self.z_i))], [float(self.s_i[j]) for j in range(len(self.s_i))], [float(self.v_i[j]) for j in range(len(self.v_i))]]
            msg.data = np.concatenate((
            [float(self.agent_id), float(self.k)],
            self.z_i,
            self.s_i,
            self.v_i
            )).tolist()

            self.pub.publish(msg)
            self.k += 1
        else:
            # Waiting for all the neighbors to send their data in association to the same istant of time
            # self.received_data[j][0][0] is the time-stamp of the first (alias oldtest, still non popped) data received from the j-th neighbor
            # self.received_data[j][0][1] is the related value
            # print('received data:', self.received_data)
            time_stamps = [False for _ in range(len(self.neighbors))]
           
            while not all(time_stamps):
                time_stamps = [self.received_data[j][0][0] == self.k - 1 if (self.received_data.get(j) and len(self.received_data[j][0]) > 0) else False
                               for j in self.neighbors]

            if all(time_stamps):
                z_old = self.z_i.copy()
                s_old = self.s_i.copy()
                v_old = self.v_i.copy()
                s_j_sum = np.zeros((d,), dtype=float)
                v_j_sum = np.zeros((d,), dtype=float)
                
                for j in self.neighbors:
                    #(_, _, s_j, v_j) = self.received_data[j].pop(0)
                    data = self.received_data[j].pop(0)
                    z_j = np.array(data[1 : 1+d])
                    s_j = np.array(data[1+d : 1+2*d])
                    v_j = np.array(data[1+2*d : 1+3*d])
                    
                    s_j_sum += self.neighbors_weights[j] * s_j
                    v_j_sum += self.neighbors_weights[j] * v_j

                grad_z_old, grad_s_old=self.compute_gradient(z_old, s_old)
                phi_old, grad_phi_old=self.phi(z_old)

                self.z_i = z_old - self.alpha * (grad_z_old + grad_phi_old*v_old)
                phi_new, _=self.phi(self.z_i)
                self.s_i = s_j_sum + phi_new - phi_old

                grad_z_new, grad_s_new=self.compute_gradient(self.z_i, self.s_i)
                self.v_i = v_j_sum + grad_s_new - grad_s_old

                msg = MsgFloat()

                msg.data = np.concatenate((
                [float(self.agent_id), float(self.k)],
                self.z_i,
                self.s_i,
                self.v_i
                )).tolist()

                self.pub.publish(msg)
                print(f"Agent {self.agent_id} at time {self.k} has value {self.s_i}")
                self.k += 1
                if self.k > self.max_iters:
                    print("Maximum iteration reached. Shutting down!")
                    # self.destroy_node()
                    # rclpy.shutdown()
                    self.finished = True
                    # Stop timer so no further callbacks are scheduled
                    self.timer.cancel()

    def compute_gradient(self, z_i, s_i):
        z_i_arr = np.array(z_i)
        s_i_arr = np.array(s_i)
        targets = np.array(self.target_location)
        grads_z = 2 * (0.5 * (z_i_arr - targets) + 0.5 * (z_i_arr - s_i_arr))
        grads_s = -2 * 0.5 * (z_i_arr - s_i_arr)
        #print('gradient shapes:', grads_z, grads_s)
        return grads_z, grads_s
    
    def phi(self, z):
        z_arr = np.array(z, dtype=float)
        grad = np.ones_like(z)
        return z_arr, grad

def main():
    rclpy.init()
    anAgent = TheAgent()
    sleep(1)
    # rclpy.spin(anAgent)
    # anAgent.destroy_node()
    # rclpy.shutdown()
    try:
        while rclpy.ok() and not anAgent.finished:
            rclpy.spin_once(anAgent, timeout_sec=0.1)
    finally:
        print("Shutting down agent cleanly...")
        anAgent.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()