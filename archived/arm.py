"""Node to send angle commands to arm"""
import rclpy
from rclpy.node import Node
import os
from ament_index_python.packages import get_package_share_directory


from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from balloon_ninja.scripts.arm.urdf_parser import load_robot
from balloon_ninja.scripts.arm.inverse_kinematics import inverse_kinematics

import numpy as np

class ArmNode(Node):

    def __init__(self):
        super().__init__("arm_node")

        package_path = get_package_share_directory('balloon_ninja')
        urdf_path = os.path.join(
            package_path,
            'urdf',
            'gen3_lite.urdf'
        )   

        # load robot dimensions for kinematics
        self.robot_arm = load_robot(urdf_path)

        self.current_joint = None
        self.target_position = None
        self.target_joint = None
        self.target_reached = None
        self.target_rotation = np.array([[0, 0, 0], [0,0,0],[0,0,0]]) # roll pitch yaw for each of the three joints, numbers are temporary
        self.joint_names = [
            'joint_1', 'joint_2', 'joint_3',
            'joint_4', 'joint_5', 'joint_6'
        ]
        self.time_per_point = .05 # seconds, should be the same as in arm_path node

        self.command_pub = self.create_publisher(
            JointTrajectory, '/joint_trajectory_controller/joint_trajectory', 10
        )
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10
        )
        self.new_loc_sub = self.create_subscription(
            PointStamped, '/new_arm_loc', self.new_loc_process, 10
        )

        self.get_logger().info('arm node initialized')

        # checks to make sure arm has sent command and command to move has been recieved
        self.create_timer(0.1, self.control_loop)


    def joint_callback(self, msg):
        """recieves current joint angles"""
        self.current_joint = [msg.position[:6]] # only first 6 to not include gripper (total is ten)

    def new_loc_process(self, msg):
        """processes new location point stamped"""
        print('new location recieved')
        self.target_position = [msg.point.x, msg.point.y, msg.point.z]
        self.target_reached = False

    def pub_joint(self):
        """publishes new joint angle"""
        msg = JointTrajectory()
        msg.joint_names = self.joint_names

        # create point (location of each of the joints)
        point = JointTrajectoryPoint()
        point.positions = self.target_joint

        # append point (can technically append multiple points for the arm to follow in order)
        msg.points.append(point)

        # msg.time_from_start.sec = self.time_per_point

        self.command_pub.publish(msg)
        self.get_logger().info('location published')

    def control_loop(self):
        """control loop - checks if arm is at the target location, if not, publishes new joint command"""
        if not self.target_reached and self.current_joint is not None and self.target_position is not None:
            self.target_joint, self.target_reached = inverse_kinematics(self.robot_arm, self.target_position, self.target_rotation, self.current_joint)
            self.pub_joint()


def main(args=None):
    """Initializes a node, runs it, and cleans up after termination.
    Input: args(list) -- list of arguments to pass into rclpy. Default None.
    """
    rclpy.init(args=args)             # Initialize communication with ROS
    node = ArmNode()   # Create our Node
    rclpy.spin(node)                  # Run the Node until ready to shutdown
    rclpy.shutdown()                  # cleanup


if __name__ == '__main__':
    main()
