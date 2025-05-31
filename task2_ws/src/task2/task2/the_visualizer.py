import rclpy
from rclpy.node import Node
from visualization_msgs.msg import Marker
from std_msgs.msg import Float32MultiArray as msg_float


class Visualizer(Node):
    def __init__(self):
        super().__init__(
            "visualizer",
            allow_undeclared_parameters=True,
            automatically_declare_parameters_from_overrides=True,
        )

        # Get parameters from launcher
        self.color_agent = self.get_parameter("color_agent").value
        self.color_target = self.get_parameter("color_target").value
        self.id = self.get_parameter("id").value
        self.color_est_bar = self.get_parameter("color_est_bar").value
        #self.color_real_bar = self.get_parameter("color_real_bar").value
        self.target_location = self.get_parameter("target_location").value

        #######################################################################################
        # Subscribe to the topic
        self.subscription = self.create_subscription(
            msg_float, f"/topic_{self.id}", self.listener_callback, 10
        )

        #######################################################################################
        # Create the publisher that will communicate with Rviz
        self.publisher = self.create_publisher(Marker, f"/visualization_topic_{self.id}", 10)

    def listener_callback(self, msg):
        d=2
        marker_agent = Marker()
        marker_target = Marker()
        marker_est_bar = Marker()

        # set the pose of the marker (orientation is omitted in this example)
        marker_agent.pose.position.x = float(msg.data[2])
        marker_agent.pose.position.y = float(msg.data[1+d])

        marker_est_bar.pose.position.x = float(msg.data[2+d])
        marker_est_bar.pose.position.y = float(msg.data[1+2*d])

        marker_target.pose.position.x = float(self.target_location[0])
        marker_target.pose.position.y = float(self.target_location[1])

        # Specify the color of the marker as RGBA
        marker_agent.color.r = self.color_agent[0]
        marker_agent.color.g = self.color_agent[1]
        marker_agent.color.b = self.color_agent[2]
        marker_agent.color.a = self.color_agent[3]
        marker_target.color.r = self.color_target[0]
        marker_target.color.g = self.color_target[1]
        marker_target.color.b = self.color_target[2]
        marker_target.color.a = self.color_target[3]
        marker_est_bar.color.r = self.color_est_bar[0]
        marker_est_bar.color.g = self.color_est_bar[1]
        marker_est_bar.color.b = self.color_est_bar[2]
        marker_est_bar.color.a = self.color_est_bar[3]
        # marker_real_bar.color.r = self.color_real_bar[0]
        # marker_real_bar.color.g = self.color_real_bar[1]
        # marker_real_bar.color.b = self.color_real_bar[2]
        # marker_real_bar.color.a = self.color_real_bar[3]


        # other options

        marker_agent.header.frame_id = "map"
        marker_agent.ns = f"agent_{self.id}"
        marker_agent.id = self.id
        marker_agent.type = Marker.SPHERE
        marker_agent.action = Marker.ADD
        marker_agent.scale.x = 1.0
        marker_agent.scale.y = 1.0
        marker_agent.scale.z = 1.0

        marker_target.header.frame_id = "map"
        marker_target.ns = f"target_{self.id}"
        marker_target.id = self.id
        marker_target.type = Marker.SPHERE
        marker_target.action = Marker.ADD
        marker_target.scale.x = 1.0
        marker_target.scale.y = 1.0
        marker_target.scale.z = 1.0

        marker_est_bar.header.frame_id = "map"
        marker_est_bar.ns = f"barycenter_est_{self.id}"
        marker_est_bar.id = self.id
        marker_est_bar.type = Marker.SPHERE
        marker_est_bar.action = Marker.ADD
        marker_est_bar.scale.x = 1.0
        marker_est_bar.scale.y = 1.0
        marker_est_bar.scale.z = 1.0

        # Publish the message
        self.publisher.publish(marker_agent)
        self.publisher.publish(marker_target)
        self.publisher.publish(marker_est_bar)
        # self.publisher.publish(marker_real_bar)

def main():
    rclpy.init()

    visualizer = Visualizer()

    try:
        rclpy.spin(visualizer)
    except KeyboardInterrupt:
        print("----- Visualizer stopped cleanly -----")
    finally:
        rclpy.shutdown()


if __name__ == "__main__":
    main()
