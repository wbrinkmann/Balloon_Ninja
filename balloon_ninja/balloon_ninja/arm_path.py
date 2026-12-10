"""Node responsible for Cartesian path planning and waypoint publication."""

import rclpy
import numpy as np
import os
from ament_index_python.packages import get_package_share_directory

from rclpy.node import Node

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState

from balloon_ninja.scripts.arm.urdf_parser import load_robot
from balloon_ninja.scripts.arm.forward_kinematics import (
    forward_kinematics,
    get_position
)
from balloon_ninja.scripts.path_finder import find_path


class ArmPathNode(Node):

    def __init__(self):
        super().__init__("arm_path_node")

        # --------------------------------------------------
        # ROBOT CONFIGURATION
        # --------------------------------------------------

        package_path = get_package_share_directory('balloon_ninja')
        urdf_path = os.path.join(
            package_path,
            'urdf',
            'gen3_lite.urdf'
        )   

        # load robot dimensions for kinematics
        self.robot_arm = load_robot(urdf_path)

        self.joint_names = [
            'joint_1',
            'joint_2',
            'joint_3',
            'joint_4',
            'joint_5',
            'joint_6'
        ]

        # --------------------------------------------------
        # PATH CONFIGURATION
        # --------------------------------------------------

        self.time_between_points = 0.05  # seconds
        self.poking_offset = 0.2         # meters
        self.dist_btw = 0.02             # meters
        self.position_tolerance = 0.01   # meters

        # --------------------------------------------------
        # ROBOT STATE
        # --------------------------------------------------

        self.current_location = None

        # --------------------------------------------------
        # INTERCEPTION STATE
        # --------------------------------------------------

        self.final_location = None
        self.sub_final_location = None

        self.intercept_time_ns = None

        self.movement_path = None
        self.path_to_poke = None

        self.time_to_poke = None
        self.time_at_ready = None
        self.time_at_poked = None

        self.staging_path_started = False
        self.staging_reached = False
        self.poke_started = False
        self.poke_completed = False

        # --------------------------------------------------
        # PATH EXECUTION STATE
        # --------------------------------------------------

        self.active_path = None
        self.path_index = 0
        self.path_executing = False
        self.path_timer = None

        # --------------------------------------------------
        # PUBLISHERS
        # --------------------------------------------------

        self.point_pub = self.create_publisher(
            PointStamped,
            '/new_arm_loc',
            10
        )

        self.time_pub = self.create_publisher(
            PointStamped,
            '/expected_time',
            10
        )

        # --------------------------------------------------
        # SUBSCRIBERS
        # --------------------------------------------------

        self.joint_sub = self.create_subscription(
            JointState,
            '/joint_states',
            self.joint_callback,
            10
        )

        self.new_loc_sub = self.create_subscription(
            PointStamped,
            '/intercept_loc',
            self.new_loc_process,
            10
        )

        # --------------------------------------------------
        # CONTROL TIMER
        # --------------------------------------------------

        self.control_timer = self.create_timer(
            0.1,
            self.control_loop
        )

        self.get_logger().info('Arm path node initialized')

    # ======================================================
    # JOINT STATE CALLBACK
    # ======================================================

    def joint_callback(self, msg):
        """Calculate current end-effector position using FK."""

        joint_positions = dict(zip(msg.name, msg.position))

        # Make sure all six arm joints are available
        if not all(name in joint_positions for name in self.joint_names):
            self.get_logger().warn(
                'Waiting for all six arm joint positions'
            )
            return

        current_joint = [
            joint_positions[name] for name in self.joint_names
        ]

        transformation_matrix = forward_kinematics(
            self.robot,
            current_joint
        )

        self.current_location = get_position(transformation_matrix)

    # ======================================================
    # INTERCEPTION CALLBACK
    # ======================================================

    def new_loc_process(self, msg):
        """Process a new predicted balloon interception location."""

        if self.current_location is None:
            self.get_logger().warn(
                'Waiting for joint states before calculating path'
            )
            return

        self.get_logger().info('New interception location received')

        # Cancel any previously executing path
        self.stop_path()

        # Get balloon interception coordinates
        self.final_location = np.array([
            msg.point.x,
            msg.point.y,
            msg.point.z
        ], dtype=float)

        # Calculate staging position below the balloon
        self.sub_final_location = np.array([
            msg.point.x,
            msg.point.y,
            msg.point.z - self.poking_offset
        ], dtype=float)

        # Get absolute interception timestamp
        self.intercept_time_ns = (
            msg.header.stamp.sec * 1_000_000_000
            + msg.header.stamp.nanosec
        )

        if self.intercept_time_ns == 0:
            self.get_logger().error(
                'Interception message has no valid timestamp'
            )
            return

        # Reset interception state
        self.staging_path_started = False
        self.staging_reached = False
        self.poke_started = False
        self.poke_completed = False

        # Generate Cartesian paths
        self.movement_path = find_path(
            self.current_location,
            self.sub_final_location,
            self.dist_btw
        )

        self.path_to_poke = find_path(
            self.sub_final_location,
            self.final_location,
            self.dist_btw
        )

        # Estimate travel times.
        # First waypoint is published immediately, so count intervals.
        self.time_at_ready = (
            max(0, len(self.movement_path) - 1)
            * self.time_between_points
        )

        self.time_to_poke = (
            max(0, len(self.path_to_poke) - 1)
            * self.time_between_points
        )

        self.time_at_poked = (
            self.time_at_ready + self.time_to_poke
        )

        self.get_logger().info(
            f'Staging position: {self.sub_final_location}'
        )

        self.get_logger().info(
            f'Interception position: {self.final_location}'
        )

        self.get_logger().info(
            f'Estimated time to staging: {self.time_at_ready:.2f}s'
        )

        self.get_logger().info(
            f'Estimated time to poke: {self.time_to_poke:.2f}s'
        )

        # Publish estimated arrival time
        self.publish_expected_time()

    # ======================================================
    # EXPECTED ARRIVAL TIME
    # ======================================================

    def publish_expected_time(self):
        """Publish estimated time of arrival at the balloon."""

        point_msg = PointStamped()

        expected_time_ns = (
            self.get_clock().now().nanoseconds
            + int(self.time_at_poked * 1e9)
        )

        point_msg.header.stamp.sec = (
            expected_time_ns // 1_000_000_000
        )

        point_msg.header.stamp.nanosec = (
            expected_time_ns % 1_000_000_000
        )

        point_msg.header.frame_id = 'base_link'

        point_msg.point.x = float(self.final_location[0])
        point_msg.point.y = float(self.final_location[1])
        point_msg.point.z = float(self.final_location[2])

        self.time_pub.publish(point_msg)

        self.get_logger().info(
            'Expected interception arrival time published'
        )

    # ======================================================
    # CARTESIAN WAYPOINT PUBLICATION
    # ======================================================

    def publish_point(self, point):
        """Publish one Cartesian waypoint."""

        point_msg = PointStamped()

        point_msg.header.stamp = self.get_clock().now().to_msg()
        point_msg.header.frame_id = 'base_link'

        point_msg.point.x = float(point[0])
        point_msg.point.y = float(point[1])
        point_msg.point.z = float(point[2])

        self.point_pub.publish(point_msg)

    # ======================================================
    # PATH EXECUTION
    # ======================================================

    def move_arm(self, path):
        """Begin publishing a path one waypoint at a time."""

        if self.path_executing:
            self.get_logger().warn(
                'Cannot start a new path while another is executing'
            )
            return

        if path is None or len(path) == 0:
            self.get_logger().error('Cannot execute an empty path')
            return

        self.active_path = path
        self.path_index = 0
        self.path_executing = True

        self.get_logger().info(
            f'Starting path with {len(path)} waypoints'
        )

        # Publish first waypoint immediately
        self.publish_next_point()

        # Start timer if more waypoints remain
        if self.path_executing:
            self.path_timer = self.create_timer(
                self.time_between_points,
                self.publish_next_point
            )

    def publish_next_point(self):
        """Publish the next waypoint in the active path."""

        if self.active_path is None:
            self.stop_path()
            return

        if self.path_index >= len(self.active_path):
            self.stop_path()
            return

        point = self.active_path[self.path_index]

        self.publish_point(point)

        self.path_index += 1

        # Check if all waypoints have been published
        if self.path_index >= len(self.active_path):

            if self.path_timer is not None:
                self.path_timer.cancel()
                self.path_timer = None

            self.path_executing = False
            self.active_path = None

            self.get_logger().info('All path waypoints published')

    def stop_path(self):
        """Stop current path execution and clean up timer."""

        if self.path_timer is not None:
            self.path_timer.cancel()
            self.path_timer = None

        self.active_path = None
        self.path_index = 0
        self.path_executing = False

    # ======================================================
    # POSITION CHECKING
    # ======================================================

    def distance_to_target(self, target):
        """Calculate Euclidean distance from current position to target."""

        return np.linalg.norm(
            self.current_location - np.array(target, dtype=float)
        )

    # ======================================================
    # MAIN CONTROL LOOP
    # ======================================================

    def control_loop(self):
        """
        Controls the arm's movement.

        Phase 1: Move to staging position.
        Phase 2: Wait until poke should begin.
        Phase 3: Move toward balloon.
        """

        # Check that an interception has been received
        if (
            self.current_location is None
            or self.sub_final_location is None
            or self.final_location is None
        ):
            return

        # Don't interrupt an active path
        if self.path_executing:
            return

        # ----------------------------------------------
        # PHASE 1: MOVE TO STAGING POSITION
        # ----------------------------------------------

        distance_to_staging = self.distance_to_target(
            self.sub_final_location
        )

        if not self.staging_reached:

            if distance_to_staging <= self.position_tolerance:

                self.staging_reached = True

                self.get_logger().info(
                    'Arm has reached staging position'
                )

            elif not self.staging_path_started:

                self.staging_path_started = True

                self.get_logger().info(
                    'Moving arm to staging position'
                )

                self.move_arm(self.movement_path)

                return

            else:
                # Path messages have been sent, but the robot
                # has not physically reached the staging position.
                return

        # ----------------------------------------------
        # PHASE 2: WAIT FOR POKE TIME
        # ----------------------------------------------

        if self.staging_reached and not self.poke_started:

            current_time_ns = (
                self.get_clock().now().nanoseconds
            )

            # Calculate when the poking movement must begin
            poke_start_time_ns = (
                self.intercept_time_ns
                - int(self.time_to_poke * 1e9)
            )

            if current_time_ns >= poke_start_time_ns:

                if current_time_ns > poke_start_time_ns:
                    self.get_logger().warn(
                        'Poke is starting later than estimated'
                    )

                self.get_logger().info(
                    'Starting balloon interception'
                )

                self.poke_started = True

                # --------------------------------------
                # PHASE 3: POKE BALLOON
                # --------------------------------------

                self.move_arm(self.path_to_poke)

                return

        # Check whether robot has physically reached balloon
        if (
            self.poke_started
            and not self.path_executing
            and not self.poke_completed
        ):
            distance_to_balloon = self.distance_to_target(
                self.final_location
            )

            if distance_to_balloon <= self.position_tolerance:
                self.poke_completed = True

                self.get_logger().info(
                    'Robot has reached balloon interception position'
                )


# ==========================================================
# MAIN
# ==========================================================

def main(args=None):

    rclpy.init(args=args)

    node = ArmPathNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.stop_path()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()