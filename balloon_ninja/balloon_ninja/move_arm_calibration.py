import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
import threading
import math

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState

from pymoveit2 import MoveIt2, MoveIt2State, GripperInterface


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

        # can edit - sets velocity to 10% of max
        self.moveit.max_velocity = 1
        self.moveit.max_acceleration = 1

        # self.orientation = [0,0.7071,0,0.7071] # quaternion of the poker position - gripper is vertical
        self.orientation = [0.5, 0.5, 0.5, 0.5]  # gripper is horizontal

        self.poking_offset = 0.3  # meters
        self.timing_margin = 200_000  # 0.2 seconds

        self.final_location = None
        self.sub_final_location = None
        self.sub_final_reached = False
        self.poked = False
        self.intercept_time = None
        self.movement_trajectory = None
        self.poke_trajectory = None
        self.time_at_ready = None
        self.time_at_poked = None
        self.current_pose = None

        self.added_time = 10  # seconds

        self.time_to_poke = None
        self.calibration = True

        self.target_reached = True
        self.reachable = False

        self.time_pub = self.create_publisher(PointStamped, "/expected_time", 10)
        self.new_loc_sub = self.create_subscription(
            PointStamped, "/intercept_loc", self.new_loc_process, 10
        )

        self.get_logger().info("move arm node initialized")

        # checks to make sure arm has sent command and command to move has been recieved
        self.create_timer(0.02, self.control_loop)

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
        q = current.pose.orientation

        self.current_pose = [p.x, p.y, p.z]
        # self.orientation = [q.x, q.y, q.z, q.w] # should be changed - but initial one is not valid

        self.final_location = [msg.point.x, msg.point.y, msg.point.z]
        # self.sub_final_location = [
        #     msg.point.x - self.poking_offset,
        #     msg.point.y,
        #     msg.point.z,
        # ]
        self.sub_final_location = self.final_location
        self.intercept_time = (
            msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        )
        self.sub_final_reached = False
        self.poked = False

        # find path, outputs JointTrajectory, check if paths are made
        paths = self.find_paths()
        if paths is None:
            print(p)
            print(q)
            returns
        self.movement_trajectory, self.poke_trajectory = paths

        # find durations - nanoseconds
        self.time_to_poke = self.get_duration(self.poke_trajectory)
        time_to_move = self.get_duration(self.movement_trajectory)
        current_time = self.get_clock().now().nanoseconds  # integer nanoseconds

        self.time_at_ready = current_time + time_to_move
        self.time_at_poked = self.time_at_ready + self.time_to_poke + self.timing_margin

        self.publish_expected_time()

        if self.time_at_poked > self.intercept_time:
            self.get_logger().warning(
                "There is not enough time to reach this interception"
            )
            print(f"time difference: {self.intercept_time - self.time_at_poked}")
            return

        self.target_reached = False
        self.reachable = True
        self.sub_final_reached = False
        self.poked = False

        if msg.header.frame_id == "calibration":
            self.calibration = True
            print("yes calibration point")
        else:
            self.calibration = False
            print("no calibration point")

    def publish_expected_time(self):
        """publish expected time that the arm will be in position to poke the balloon"""
        point_msg = PointStamped()

        point_msg.header.stamp.sec, point_msg.header.stamp.nanosec = divmod(
            self.time_at_poked, 1_000_000_000
        )

        point_msg.header.frame_id = "base_link"

        point_msg.point.x = self.final_location[0]
        point_msg.point.y = self.final_location[1]
        point_msg.point.z = self.final_location[2]

        self.time_pub.publish(point_msg)
        self.get_logger().info("expected time msg published")

    def find_paths(self):
        """find and return movement path and poke path"""
        self.get_logger().info(f"INTERCEPT position: {self.final_location}")

        self.get_logger().info(f"STAGING position: {self.sub_final_location}")

        self.get_logger().info(f"REQUESTED orientation: {self.orientation}")

        solution = self.moveit.compute_ik(
            position=self.sub_final_location,
            quat_xyzw=self.orientation,
            ik_link_name="tool_frame",
        )

        self.get_logger().info(f"STAGING IK found: {solution is not None}")

        # if it is calibrating, the orientation of the end effector matters.
        if self.calibration:
            movement_trajectory = self.moveit.plan(
                position=self.sub_final_location,
                quat_xyzw=self.orientation,
            )
        else:
            movement_trajectory = self.moveit.plan(
                position=self.sub_final_location,
                quat_xyzw=self.orientation,
                cartesian=False,
            )

        # check that plan worked
        if movement_trajectory is None or not movement_trajectory.points:
            self.get_logger().error("staging planning failed")
            return

        # last point of movement path
        poke_start = JointState()
        poke_start.name = list(movement_trajectory.joint_names)
        poke_start.position = list(
            movement_trajectory.points[-1].positions
        )  # joint angles, last point

        staging_pose = self.moveit.compute_fk(
            joint_state=poke_start,
        )
        q = staging_pose.pose.orientation

        # plan poke path from last point of movement path
        poke_trajectory = self.moveit.plan(
            position=self.final_location,
            quat_xyzw=[q.x, q.y, q.z, q.w],
            start_joint_state=poke_start,  # This specifies the start.
            cartesian=True,  # so it moves in a straight line
            cartesian_max_step=0.005,
            cartesian_fraction_threshold=1.0,
        )

        # check that plan worked
        if poke_trajectory is None or not poke_trajectory.points:
            self.get_logger().error("poke planning failed")
            return

        return movement_trajectory, poke_trajectory

    def get_duration(self, path):
        """find how long a given path will take in nanoseconds"""
        t = path.points[-1].time_from_start
        print(f"expected:time: {t}")
        return t.sec * 1_000_000_000 + t.nanosec

    def execute_and_wait(self, trajectory):
        """execute trajectory and wait until it is done"""
        submitted = self.moveit.execute(trajectory)

        if submitted is False:
            return False

        return self.moveit.wait_until_executed()

    def control_loop(self):
        """checks which movement trajectory the robot should take if any
        and sends the movement command"""
        # send movement is not reachable or target has already been reached
        if self.target_reached or not self.reachable:
            return

        # execute movement to sub_final_location (ready to poke)
        if not self.sub_final_reached:
            self.get_logger().info("Moving to staging")

            if not self.execute_and_wait(self.movement_trajectory):
                # if not sub final location not reached
                self.reachable = False
                self.target_reached = True
                self.get_logger().error(
                    "Staging execution failed; stopping this attempt"
                )
                return

            self.sub_final_reached = True
            self.get_logger().info("Staging movement completed")
            return

        if self.poked:
            # already poked.
            return

        now = self.get_clock().now().nanoseconds
        poke_start_time = self.intercept_time - self.time_to_poke - self.added_time

        # stay in position to poke until poke time
        if now < poke_start_time:
            return

        # tolerance for timer delay: 50 milliseconds
        max_lateness = 50_000_000

        # should we just cancel the poke if it is too late?
        # if now - poke_start_time > max_lateness:
        #     self.get_logger().warning("Missed poke start time; skipping")
        #     self.reachable = False
        #     self.target_reached = True
        #     return

        # self.poked = True
        # self.get_logger().info("starting poke")

        # # start poke movement, check to make sure it executes.
        # if not self.execute_and_wait(self.poke_trajectory):
        #     self.reachable = False
        #     self.target_reached = True
        #     self.get_logger().error("Poke execution failed; stopping this attempt")
        #     return

        # if not self.calibration:
        #     self.moveit.move_to_pose(
        #         position=self.sub_final_location, quat_xyzw=self.orientation
        #     )

        self.target_reached = True
        self.reachable = False
        self.get_logger().info("Poke movement completed")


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
