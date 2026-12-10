"""Node to send arm path to arm"""
import rclpy
from rclpy.node import Node
import os
from ament_index_python.packages import get_package_share_directory

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState

from balloon_ninja.scripts.arm.urdf_parser import load_robot
from balloon_ninja.scripts.arm.forward_kinematics import forward_kinematics, get_position
from balloon_ninja.scripts.path_finder import find_path

class ArmPathNode(Node):

    def __init__(self):
        super().__init__("arm_path_node")

        package_path = get_package_share_directory('balloon_ninja')
        urdf_path = os.path.join(
            package_path,
            'urdf',
            'gen3_lite.urdf'
        )   

        # load robot dimensions for kinematics
        self.robot_arm = load_robot(urdf_path)

        self.time_between_points = .05 #seconds should be tuned
        self.poking_offset = 0.2 # meters
        self.dist_btw = 0.02 # meters

        self.final_location = None
        self.sub_final_location = None
        self.sub_final_reached = False
        self.poked = False
        self.intercept_time = None
        self.movement_path = None
        self.path_to_poke = None
        self.time_to_poke = None
        self.time_at_ready = None
        self.time_at_poked = None
        self.current_location = None

        self.point_to_be_published = None

        self.target_reached = False

        self.point_pub = self.create_publisher(
            PointStamped, '/new_arm_loc', 10
        )
        self.time_pub = self.create_publisher(
            PointStamped, '/expected_time', 10
        )
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, 10
        )
        self.new_loc_sub = self.create_subscription(
            PointStamped, '/intercept_loc', self.new_loc_process, 10
        )

        self.get_logger().info('arm path node initialized')

        # checks to make sure arm has sent command and command to move has been recieved
        self.create_timer(0.1, self.control_loop)


    def joint_callback(self, msg):
        """recieves current joint angles and checks if it is in the right position"""
        current_joint = msg.position[:6] # only first 6 to not include gripper (total is ten)
        transformation_matrix = forward_kinematics(self.robot, current_joint)
        self.current_location = get_position(transformation_matrix)

    def new_loc_process(self, msg):
        """processes intercept location message"""
        # check that a current location has been recieved already so find path works.
        if self.current_location is None:
            self.get_logger().warn("Waiting for joint states before calculating path.")
            return  
            
        print('new location recieved')
        self.final_location = [msg.point.x, msg.point.y, msg.point.z]
        self.sub_final_location = [msg.point.x, msg.point.y, msg.point.z - self.poking_offset]
        self.intercept_time = msg.header.stamp.sec 
        self.sub_final_reached = False
        self.poked = False
        self.movement_path = find_path(self.current_location, self.sub_final_location, self.dist_btw)
        self.path_to_poke = find_path(self.sub_final_location, self.final_location, self.dist_btw)
        self.time_to_poke = self.time_between_points*len(self.path_to_poke)
        self.time_at_ready = self.time_between_points*len(self.movement_path)
        self.time_at_poked = self.time_at_ready + self.time_to_poke
        # if self.time_at_poked+current time < self.intercept_time we should be good to go but to check we should publish the two
        # if the expected publish time cannnot be done, the balloon tracker should send a new location to intercept with
        self.publish_expected_time()

    def publish_expected_time(self):
        """publish expected time that the arm will be in position to poke the balloon"""     
        if self.point_to_be_published is None:
            print('there is a problem with the point to be published it does not exist')
            return
        x, y, z = self.point_to_be_published
        point_msg = PointStamped()

        expected_time = self.get_clock().now().nanoseconds + int(
            self.time_at_poked * 1e9) #convert to nanoseconds
        
        point_msg.header.stamp.nanosec = expected_time
        point_msg.header.frame_id = 'base_link'

        point_msg.point.x = float(x)
        point_msg.point.y = float(y)
        point_msg.point.z = float(z)

        self.time_pub.publish(point_msg)
        self.get_logger().info('expected time msg published')


    def publish_point(self):
        """publishes new location point"""
        x, y, z = self.point_to_be_published
        point_msg = PointStamped()
        
        point_msg.header.stamp = self.get_clock().now().to_msg()
        point_msg.header.frame_id = 'base_link'

        point_msg.point.x = float(x)
        point_msg.point.y = float(y)
        point_msg.point.z = float(z)

        self.point_pub.publish(point_msg)
        self.get_logger().info('new location msg published')
    
    def move_arm(self, path):
        """moves the arm according to the path by publishing arm location points on a timer"""
        for point in path:
            self.point_to_be_published = point
            self.pause_timer = self.create_timer(self.time_between_points, self.publish_point)

    def control_loop(self):
        """control loop - checks for time that the robot needs to get to location
        sees if robot has gotten to previously sent location
        send new location for the robot to get to based on created path"""
        if self.current_location is not None and self.sub_final_location is not None and self.final_location is not None:
            if self.current_location == self.sub_final_location and \
                self.current_time + self.time_to_poke <= self.interception_time:
                # arm is in position to poke balloon and the time has come to poke the balloon
                print('poking balloon')
                self.move_arm(self.poke_path)
                print('balloon poked')
            elif self.current_location != self.sub_final_location:
                # arm needs to move in position to be able to poke the balloon
                print('arm moving to sub final location')
                self.move_arm(self.movement_path)
                print('arm at sub_final location')
        #constantly checks for the two movement paths needed otherwise, arm does not need to move
        # print('no movement necessary')


def main(args=None):
    """Initializes a node, runs it, and cleans up after termination.
    Input: args(list) -- list of arguments to pass into rclpy. Default None.
    """
    rclpy.init(args=args)             # Initialize communication with ROS
    node = ArmPathNode()   # Create our Node
    rclpy.spin(node)                  # Run the Node until ready to shutdown
    rclpy.shutdown()                  # cleanup


if __name__ == '__main__':
    main()
