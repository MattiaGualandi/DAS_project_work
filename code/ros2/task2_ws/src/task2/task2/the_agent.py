import rclpy
from rclpy.node import Node
from time import sleep
from std_msgs.msg import Float64MultiArray as MsgFloat
import numpy as np
from task2.globals import COMUNICATION_RATE as CR
from task2.utils_ros2 import aggregative_cost_fcn, aggregative_collision_avoidance_cost_fcn, phi

class TheAgent(Node):
    def __init__(self):
        super().__init__(
            "parametric_agent",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True
        )
        
        self.init_parameters()

        self.get_logger().info(f"I'm ready")
        self.get_logger().info(f"My neighbors are: {self.neighbors}")
        self.get_logger().info(f"My starting state is: {self.z0}")
        self.get_logger().info(f"My target location is: {self.target_location}")

        self.pub = self.create_publisher(MsgFloat, f"/topic_{self.agent_id}", 10)
        self.startup_timer = self.create_timer(CR, self.timer_callback)

        for j in self.neighbors:
            self.create_subscription(
                MsgFloat,
                f"/topic_{j}",
                self.listener_callback,
                10
            )

        self.received_data = {j: [] for j in self.neighbors}

    def init_parameters(self):
        get_param = self.get_parameter
        self.agent_id = get_param("id").value
        self.neighbors = get_param("neighbors").value
        self.neighbors.append(int(self.agent_id))

        self.neighbors_weights = get_param("adj_matrix").value
        self.target_location = get_param("target_location").value
        self.z0 = get_param("xzero").value
        self.max_iters = get_param("max_iter").value
        self.alpha = get_param("alpha").value
        self.gamma = get_param("gamma").value

        self.collision_avoidance = get_param("collision_avoidance").value
        self.d_safe = get_param("d_safe").value
        if self.collision_avoidance:
            self.get_logger().info("Collision avoidance enabled")
            self.agg_cost_fcn = aggregative_collision_avoidance_cost_fcn(
                np.array(self.target_location), self.gamma, self.d_safe, kappa=0.002)
        else:
            self.agg_cost_fcn = aggregative_cost_fcn(np.array(self.target_location), self.gamma)

        self.phi = phi

        self.k = 0
        self.finished = False


    def listener_callback(self, msg):
        j = int(msg.data[0])
        msg_j = msg.data[1:]
        self.received_data[j].append(msg_j)

    def timer_callback(self):
        if self.k == 0:
            self.initialize_agent_state()
            self.k += 1
        else:
            time_stamps = [self.received_data[j][0][0] == self.k - 1 if (len(self.received_data[j]) > 0) else False for j in self.neighbors]

            if all(time_stamps):
                self.gradient_tracking_step()
                self.time_stamps = {j: False for j in self.neighbors}
                self.k += 1

                if self.k > self.max_iters - 1:
                    self.get_logger().info("Maximum iteration reached. Shutting down!")
                    self.finished = True

    def initialize_agent_state(self):
        self.z_i = np.array(self.z0)
        self.s_i = self.phi(self.z_i)[0]
        if self.collision_avoidance:
            self.v_i = self.agg_cost_fcn(self.z_i, [0, 0], self.s_i)[2]
        else:        
            self.v_i = self.agg_cost_fcn(self.z_i, self.s_i)[2]
        self.publish_agent_state()

    def gradient_tracking_step(self):
        d = len(self.z_i)
        z_old = self.z_i.copy()
        s_old = self.s_i.copy()
        v_old = self.v_i.copy()
        z_neighbors = []
        s_j_sum = np.zeros((d,), dtype=float)
        v_j_sum = np.zeros((d,), dtype=float)


        for j in self.neighbors:
            data = self.received_data[j].pop(0)
            z_j = np.array(data[1:1 + d])
            s_j = np.array(data[1 + d:1 + 2 * d])
            v_j = np.array(data[1 + 2 * d:1 + 3 * d])

            z_neighbors.append(z_j)
            s_j_sum += self.neighbors_weights[j] * s_j
            v_j_sum += self.neighbors_weights[j] * v_j

        _, grad_z_old, grad_s_old = self.agg_cost_fcn(z_old, z_neighbors, s_old) if self.collision_avoidance else self.agg_cost_fcn(z_old, s_old)
        phi_old, grad_phi_old = self.phi(z_old)

        self.z_i = z_old - self.alpha * (grad_z_old + grad_phi_old * v_old)
        phi_new, _ = self.phi(self.z_i)
        self.s_i = s_j_sum + phi_new - phi_old

        _, _, grad_s_new = self.agg_cost_fcn(self.z_i, z_neighbors, self.s_i) if self.collision_avoidance else self.agg_cost_fcn(self.z_i, self.s_i)
        self.v_i = v_j_sum + grad_s_new - grad_s_old

        self.get_logger().info(f"At time {self.k} estimates baricenter at {self.s_i}")
        self.publish_agent_state()

    def publish_agent_state(self):
        msg = MsgFloat()
        msg.data = np.concatenate((
            [float(self.agent_id), float(self.k)],
            self.z_i,
            self.s_i,
            self.v_i
        )).tolist()
        self.pub.publish(msg)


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
        anAgent.get_logger().info("Shutting down agent cleanly...")
        anAgent.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()