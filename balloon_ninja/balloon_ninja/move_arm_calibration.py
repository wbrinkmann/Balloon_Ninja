"""arm movement node for calibration - uses pymoveit2 path planning"""
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState

from pymoveit2 import MoveIt2


class MoveArm(Node):

    def __init__(self):
        super().__init__("move_arm_calibration")

        self.moveit = MoveIt2(
            node=self,
            joint_names=[
                "joint_1",
                "joint_2",
                "joint_3",
                "joint_4",
                "joint_5",
                "joint_6",
            ],
            base_link_name="base_link",
            end_effector_name="tool_frame",
            group_name="arm",
            callback_group=ReentrantCallbackGroup(),
        )

        # set velocity to 100%
        self.moveit.max_velocity = 1
        self.moveit.max_acceleration = 1

        self.orientation = [0.5, 0.5, 0.5, 0.5]  # gripper is horizontal

        self.poking_offset = 0.3  # meters
        self.timing_margin = 200_000  # 0.2 seconds

        self.final_location = None
        self.intercept_time = None
        self.movement_trajectory = None
        self.current_pose = None

        self.target_reached = True
        self.reachable = False

        self.new_loc_sub = self.create_subscription(
            PointStamped, "/calibration_loc," self.new_loc_process, 10
        )

        self.get_logger().info("move arm node initialized")


    def new_loc_process(self, msg):
        """recieve and process interception location and time"""
        current = self.moveit.compute_fk()

        # checks if previous target has been reached before processing next location
        # or if the target is not reachable, process new point and time
        if current is None:
            self.get_logger().error("Could not get the current tool pose")
            return

        # checks if current point has been processed
        if not self.target_reached:
            return

        print("new location recieved")

        p = current.pose.position

        self.current_pose = [p.x, p.y, p.z]

        self.final_location = [msg.point.x, msg.point.y, msg.point.z]

        # find path, outputs JointTrajectory, check if paths are made
        self.movement_trajectory = self.find_paths()

        if self.movement_trajectory is None:
            self.get_logger().error("Could not find path")
            return

        if not self.execute_and_wait(self.movement_trajectory):
            self.get_logger().error("movement error")
            return

        print('path completed - waiting for april tag to be found')

    def find_paths(self):
        """find and return movement path and poke path"""
        self.get_logger().info(f"sent position: {self.final_location}")

        solution = self.moveit.compute_ik(
            position=self.final_location,
            quat_xyzw=self.orientation,
            ik_link_name="tool_frame",
        )

        self.get_logger().info(f"IK found: {solution is not None}")


        movement_trajectory = self.moveit.plan(
            position=self.final_location,
            quat_xyzw=self.orientation,
            cartesian=False,
        )

        # check that plan worked
        if movement_trajectory is None or not movement_trajectory.points:
            self.get_logger().error("staging planning failed")
            return

        return movement_trajectory

    def execute_and_wait(self, trajectory):
        """execute trajectory and wait until it is done
        
        Args: 
            trajectory: JointTrajectory object of how the arm should move
            
        Returns:
            Boolean of if the movement is executed or not. True if executed."""
        submitted = self.moveit.execute(trajectory)

        if submitted is False:
            return False

        return self.moveit.wait_until_executed()


def main(args=None):
    """Initializes a node, runs it, and cleans up after termination.
    Input: args(list) -- list of arguments to pass into rclpy. Default None.
    """
    rclpy.init(args=args)  # Initialize communication with ROS
    node = MoveArm()  # Create our Node

    # so that we can process MoveIt responses
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)

    try:
        executor.spin()  # Run the Node until ready to shutdown
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()  # cleanup


if __name__ == "__main__":
    main()
