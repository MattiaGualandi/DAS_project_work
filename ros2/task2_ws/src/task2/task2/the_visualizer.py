import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker, MarkerArray
import os, json

class Visualizer(Node):
    def __init__(self):
        super().__init__('visualizer', allow_undeclared_parameters=True,
                         automatically_declare_parameters_from_overrides=True)

        # Load agent data from JSON
        json_path = os.path.join(os.getcwd(), 'aggregated_data.json')
        with open(json_path, 'r') as f:
            self.agents_data = json.load(f)

        # Get parameters from launch
        self.color_agent   = self.get_parameter('color_agent').value
        self.color_target  = self.get_parameter('color_target').value
        self.color_est_bar = self.get_parameter('color_est_bar').value
        self.color_real_bar = self.get_parameter('color_real_bar').value

        self.ids           = self.get_parameter('ids').value
        self.max_iter      = self.get_parameter('max_iter').value
        tgt_flat           = self.get_parameter('target_location').value
        self.targets       = [tgt_flat[i:i+2] for i in range(0, len(tgt_flat), 2)]

        self.finished = False

        # Publisher for MarkerArray
        self.pub = self.create_publisher(MarkerArray, '/visualization_topic', 10)

        # Iteration index
        self.k = 0

        # Periodic timer callback (every 1 second)
        self.timer = self.create_timer(1, self.marker_callback)

    def marker_callback(self):        
        m_agents   = MarkerArray()
        m_targets  = MarkerArray()
        m_est_bars = MarkerArray()
        m_real_bars = MarkerArray()

        z=[]

        for i in self.ids:
            # save the current position of the agent
            z.append(self.agents_data[f'{i}']['z'][self.k])

            # Agent marker
            agent_m = self._make_marker(ns='agent', mid=i,
                                        pos=self.agents_data[f'{i}']['z'][self.k],
                                        color=self.color_agent)
            m_agents.markers.append(agent_m)

            # Target marker
            target_m = self._make_marker(ns='target', mid=i,
                                         pos=self.targets[i],
                                         color=self.color_target)
            m_targets.markers.append(target_m)

            # Estimated barycenter marker
            est_m = self._make_marker(ns='bary_est', mid=i,
                                      pos=self.agents_data[f'{i}']['s'][self.k],
                                      color=self.color_est_bar)
            m_est_bars.markers.append(est_m)

        # Compute barycenter position
        barycenter = [sum(coord) / len(z) for coord in zip(*z)]

        # Real barycenter marker
        real_m = self._make_marker(ns='bary_real', mid=i,
                                    pos=barycenter,
                                    color=self.color_real_bar)
        m_real_bars.markers.append(real_m)

        # Publish all marker arrays
        self.pub.publish(m_agents)
        self.pub.publish(m_targets)
        self.pub.publish(m_est_bars)
        self.pub.publish(m_real_bars)

        self.get_logger().info(f'Published frame {self.k}')
        self.k += 1

        if self.k > self.max_iter:
            print("Maximum iteration reached. Shutting down!")
            self.finished = True
            # Stop timer so no further callbacks are scheduled
            self.timer.cancel()

    def _make_marker(self, ns: str, mid: int, pos, color):
        m = Marker()
        m.header.frame_id = 'map'
        m.ns = ns
        m.id = mid
        m.type = Marker.SPHERE
        m.action = Marker.ADD
        m.pose.position.x = float(pos[0])
        m.pose.position.y = float(pos[1])
        m.scale.x = m.scale.y = m.scale.z = 2.5  # Size of the marker
        m.color.r, m.color.g, m.color.b, m.color.a = color
        m.lifetime.sec = 0  # Persistent marker (doesn't expire)
        return m

def main():
    rclpy.init()
    aVisualizer = Visualizer()
    try:
        while rclpy.ok() and not aVisualizer.finished:
            rclpy.spin_once(aVisualizer, timeout_sec=0.1)
    finally:
        print("Shutting down visualizer cleanly...")
        aVisualizer.destroy_node()
        rclpy.shutdown()
    # try:
    #     rclpy.spin(node)
    # except KeyboardInterrupt:
    #     pass
    # rclpy.shutdown()

if __name__ == '__main__':
    main()
