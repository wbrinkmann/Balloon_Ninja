import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration


class RobotFrameTesting(Node):

    def __init__(self):
        super().__init__('robot_frame_testing')

        self.point_pub = self.create_publisher(PointStamped, '/intercept_loc', 10)
        self.timer = self.create_timer(1.0, self.publish_point)
        # self.points = [(0.5, 0.5, 0.5), (0.5, -0.5, 0.5)]
        # self.points = [(1.5, 1.5, 1.5), (1.5, -1.5, 1.5)]
        # self.points = [
        #     (0.30, 0.10, 0.65),
        # ]
        self.points = [
                    (0.30, 0.10, 0.65),
                ]
        self.current_point = 0
        print('iniritalized')

    def publish_point(self):

        x, y, z = self.points[self.current_point]
        point_msg = PointStamped()

        point_msg.header.stamp = (
    self.get_clock().now() + Duration(seconds=20.0)
).to_msg()          
        point_msg.header.frame_id = 'base_link'

        point_msg.point.x = float(x)
        point_msg.point.y = float(y)
        point_msg.point.z = float(z)

        self.point_pub.publish(point_msg)
        print('msg published')

        self.current_point += 1

        if self.current_point >= len(self.points):
            self.timer.cancel()

            print('finished publishing')

def main(args=None):
    rclpy.init(args=args)
    node = RobotFrameTesting()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()

    