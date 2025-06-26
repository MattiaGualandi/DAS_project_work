import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
import os
import json
import numpy as np
from task2.globals import COMUNICATION_RATE as CR
from task2.utils_ros2 import phi


class Visualizer(Node):
    def __init__(self):
        super().__init__('visualizer', allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)

        self.load_data()
        self.init_parameters()

        self.pub = self.create_publisher(MarkerArray, '/visualization_topic', 10)       

        self.initial_cr = CR
        self.final_cr = CR / 20
        self.timer = self.create_timer(self.initial_cr, self.marker_callback)

    def load_data(self):
        json_path = os.path.join(os.getcwd(), 'aggregated_data.json')
        with open(json_path, 'r') as f:
            self.agents_data = json.load(f)

    def init_parameters(self):
        get_param = self.get_parameter
        self.color_agent = get_param('color_agent').value
        self.color_target = get_param('color_target').value
        self.color_est_bar = get_param('color_est_bar').value
        self.color_real_bar = get_param('color_real_bar').value
        self.ids = get_param('ids').value
        self.max_iter = get_param('max_iter').value

        tgt_flat = get_param('target_location').value
        self.targets = np.array(tgt_flat).reshape(-1, 2)
        self.k = 0
        self.finished = False

    def marker_callback(self):
        if self.k >= self.max_iter:
            self.get_logger().info("Maximum iteration reached. Shutting down!")
            self.finished = True
            self.timer.cancel()
            return

        z_k = np.array([self.agents_data[str(i)]['z'][self.k] for i in self.ids])
        s_k = np.array([self.agents_data[str(i)]['s'][self.k] for i in self.ids])

        markers = [
            self.make_marker('agent', i, z_k[idx], self.color_agent)
            for idx, i in enumerate(self.ids)
        ] + [
            self.make_marker('target', i, self.targets[i], self.color_target)
            for i in self.ids
        ] + [
            self.make_marker('bary_est', i, s_k[idx], self.color_est_bar)
            for idx, i in enumerate(self.ids)
        ]

        barycenter = np.mean(phi(z_k)[0], axis=0)
        markers.append(self.make_marker('bary_real', 9999, barycenter, self.color_real_bar, size=2.55))

        marker_array = MarkerArray(markers=markers)

        self.pub.publish(marker_array)
        self.get_logger().info(f'Published iteration {self.k}')
        
        self.k += 1

        self.timer.cancel()
        new_cr = self.get_dynamic_cr(self.k)
        self.timer = self.create_timer(new_cr, self.marker_callback)

    def get_dynamic_cr(self, k):
        t = k / (self.max_iter - 1)
        return self.final_cr + (self.initial_cr - self.final_cr) * np.exp(-8 * t)

    def make_marker(self, ns: str, mid: int, pos, color, size=2.5):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x, m.pose.position.y = float(pos[0]), float(pos[1])
        m.pose.position.z = 0.0
        m.scale.x = m.scale.y = m.scale.z = size
        m.color.r, m.color.g, m.color.b, m.color.a = color
        m.lifetime.sec = 0
        return m


def main():
    rclpy.init()
    visualizer = Visualizer()
    try:
        while rclpy.ok() and not visualizer.finished:
            rclpy.spin_once(visualizer, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        print("Shutting down visualizer cleanly...")
        visualizer.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()