from builtin_interfaces.msg import Duration
from geometry_msgs.msg import PointStamped
from pymoveit2 import MoveIt2
import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


class MoveArmAI(Node):

    def __init__(self):
        super().__init__("move_arm_new")

        self.joint_names = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
        ]

        self.moveit = MoveIt2(
            node=self,
            joint_names=self.joint_names,
            base_link_name="base_link",
            end_effector_name="tool_frame",
            group_name="arm",
            callback_group=ReentrantCallbackGroup(),
        )

        self.offset_time = 200_000_000  # initial 80_000_000

        # Horizontal gripper orientation matching calibration
        self.orientation = [0.5, 0.5, 0.5, 0.5]

        # Spatial and poking offsets (meters)
        self.poke_offset = 0.10  # stages 10 cm behind drop plane, then thrusts forward
        self.tip_offset = 0.00  # positive = stop further back for a longer poker; negative = reach further forward
        self.lead_time_sec = 0.10  # positive = complete thrust 0.10s earlier so tip meets falling balloon

        # Ready/home position pulled back by poke_offset in the center of the drop zone
        self.ready_pose = [0.35, 0.00, 0.42 - self.poke_offset]
        # self.ready_pose = [0.35 - self.poke_offset, 0.00, 0.42]

        # Gentle Kortex-safe limits to avoid triggering servoing faults on reversals
        self.timing_margin = 0
        self.max_joint_speed = 0.9  # rad/s ceiling
        self.min_move_time = 0.35  # seconds minimum move duration
        self.poke_thrust_time = 0.25  # seconds for the forward poke thrust

        self.final_location = None
        self.time_at_poked = None
        self.calibration = False
        self.current_joints = None
        self.busy = False
        self.reset_at_ns = None
        self.initialized_pose = False
        self.last_prealign_ns = 0

        self.traj_pub = self.create_publisher(
            JointTrajectory, "/joint_trajectory_controller/joint_trajectory", 10
        )
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self.joint_state_cb, 10
        )

        self.time_pub = self.create_publisher(PointStamped, "/expected_time", 10)
        self.new_loc_sub = self.create_subscription(
            PointStamped, "/intercept_loc", self.new_loc_process, 10
        )

        self.get_logger().info(
            "move_arm_ai node initialized (Kortex-Safe Pre-Align + Forward Poke)"
        )
        self.create_timer(0.05, self.reset_loop)

    def joint_state_cb(self, msg: JointState):
        """Cache latest joint positions in self.joint_names order."""
        if not msg.name or not msg.position:
            return
        pos_map = dict(zip(msg.name, msg.position))
        if all(j in pos_map for j in self.joint_names):
            self.current_joints = [pos_map[j] for j in self.joint_names]

    def solve_seeded_ik(self, position, seed_joints=None):
        """Solve IK seeded with seed_joints (or current_joints) to prevent wrist flips."""
        seed = seed_joints if seed_joints is not None else self.current_joints
        start_js = None
        if seed is not None:
            start_js = JointState()
            start_js.name = list(self.joint_names)
            start_js.position = list(seed)

        solution = self.moveit.compute_ik(
            position=position,
            quat_xyzw=self.orientation,
            ik_link_name="tool_frame",
            start_joint_state=start_js,
        )
        if solution is None or not solution.position:
            return None

        ik_map = dict(zip(solution.name, solution.position))
        if not all(j in ik_map for j in self.joint_names):
            return None

        return [ik_map[j] for j in self.joint_names]

    def compute_segment_duration(
        self, start_joints, end_joints, min_sec: float
    ) -> float:
        """Estimate travel time between two joint configurations at <= max_joint_speed."""
        if start_joints is None:
            return max(min_sec, 0.60)
        max_delta = max(abs(t - c) for t, c in zip(end_joints, start_joints))
        return max(min_sec, max_delta / self.max_joint_speed)

    def make_point(self, joints, time_sec: float) -> JointTrajectoryPoint:
        """Build a JointTrajectoryPoint with a given time_from_start."""
        pt = JointTrajectoryPoint()
        pt.positions = [float(q) for q in joints]
        pt.velocities = [0.0] * len(self.joint_names)
        sec = int(time_sec)
        nanosec = int((time_sec - sec) * 1_000_000_000)
        pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
        return pt

    def send_single_trajectory(self, target_joints, duration_sec: float):
        """Publish a single-waypoint JointTrajectory."""
        traj = JointTrajectory()
        traj.joint_names = list(self.joint_names)
        traj.points.append(self.make_point(target_joints, duration_sec))
        self.traj_pub.publish(traj)

    def send_poke_trajectory(
        self,
        staging_joints,
        strike_joints,
        stage_sec: float,
        poke_end_sec: float,
        retract_end_sec: float,
    ):
        """Publish a smooth 3-waypoint trajectory: stage -> thrust forward -> retract back."""
        traj = JointTrajectory()
        traj.joint_names = list(self.joint_names)
        traj.points.append(self.make_point(staging_joints, stage_sec))
        traj.points.append(self.make_point(strike_joints, poke_end_sec))
        traj.points.append(self.make_point(staging_joints, retract_end_sec))
        self.traj_pub.publish(traj)

    def new_loc_process(self, msg: PointStamped):
        """Stage behind the balloon while held at top, then thrust forward to poke on drop."""
        if self.busy:
            return

        self.calibration = msg.header.frame_id == "calibration"
        is_prealign = msg.header.frame_id == "pre_align"

        if self.calibration:
            self.final_location = [msg.point.x, msg.point.y, msg.point.z]
        else:
            self.final_location = [
                max(0.22, min(0.44, msg.point.x - self.tip_offset)),
                max(-0.22, min(0.22, msg.point.y)),
                max(0.30, min(0.58, msg.point.z)),
            ]

        # staging_location = [
        #     max(0.18, self.final_location[0] - self.poke_offset),
        #     self.final_location[1],
        #     self.final_location[2],
        # ]
        staging_location = [
            max(0.18, self.final_location[0]),
            self.final_location[1],
            self.final_location[2] - self.poke_offset,
        ]

        current_time = self.get_clock().now().nanoseconds

        # 1. Smoothly pre-align to STAGING pose while balloon is held near top of frame
        if is_prealign:
            if (
                current_time - self.last_prealign_ns < 400_000_000
            ):  # 2.5 Hz max to avoid controller chatter
                return
            staging_joints = self.solve_seeded_ik(staging_location)
            if staging_joints is not None:
                # Skip tiny micro-adjustments (< ~1.4 deg) so Kortex servo loop stays settled
                if self.current_joints is not None:
                    max_delta = max(
                        abs(t - c) for t, c in zip(staging_joints, self.current_joints)
                    )
                    if max_delta < 0.025:
                        return
                move_sec = self.compute_segment_duration(
                    self.current_joints, staging_joints, min_sec=0.60
                )
                self.send_single_trajectory(staging_joints, move_sec)
                self.last_prealign_ns = current_time
            return

        intercept_time = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec

        # Solve IK for staging first, then seed strike IK from staging so wrist never flips
        staging_joints = self.solve_seeded_ik(staging_location)
        if staging_joints is None:
            self.get_logger().warning(f"Staging IK failed for {staging_location}")
            return

        strike_joints = self.solve_seeded_ik(
            self.final_location, seed_joints=staging_joints
        )
        if strike_joints is None:
            self.get_logger().warning(f"Strike IK failed for {self.final_location}")
            return

        # Compute timing for: current -> staging -> forward poke
        stage_sec = self.compute_segment_duration(
            self.current_joints, staging_joints, min_sec=0.15
        )
        thrust_sec = self.compute_segment_duration(
            staging_joints, strike_joints, min_sec=self.poke_thrust_time
        )
        total_to_poke_sec = stage_sec + thrust_sec

        self.time_at_poked = (
            current_time + int(total_to_poke_sec * 1_000_000_000) + self.timing_margin
        )
        self.publish_expected_time()

        # Check if arm can reach staging + complete forward poke before balloon passes
        if (
            not self.calibration
            and self.time_at_poked > intercept_time + self.offset_time
        ):
            self.get_logger().warning(
                f"Not enough time to stage+poke at z={self.final_location[2]:.2f}m "
                f"(need {total_to_poke_sec:.2f}s)"
            )
            return

        # Apply lead_time_sec so the forward thrust finishes slightly ahead of intercept_time
        rem_sec = max(
            total_to_poke_sec,
            ((intercept_time - current_time) * 1e-9) - self.lead_time_sec,
        )
        stage_arrival_sec = max(stage_sec, rem_sec - thrust_sec)
        poke_arrival_sec = stage_arrival_sec + thrust_sec
        retract_arrival_sec = poke_arrival_sec + 0.45

        self.busy = True
        self.reset_at_ns = (
            current_time + int(retract_arrival_sec * 1_000_000_000) + 200_000_000
        )

        self.send_poke_trajectory(
            staging_joints=staging_joints,
            strike_joints=strike_joints,
            stage_sec=stage_arrival_sec,
            poke_end_sec=poke_arrival_sec,
            retract_end_sec=retract_arrival_sec,
        )

        self.get_logger().info(
            f"POKE SEQUENCE -> stage {[round(v, 2) for v in staging_location]} @ {stage_arrival_sec:.2f}s, "
            f"thrust {[round(v, 2) for v in self.final_location]} @ {poke_arrival_sec:.2f}s"
        )

    def publish_expected_time(self):
        """Publish expected poke arrival time so balloon_tracker can lower y_strike if needed."""
        point_msg = PointStamped()
        point_msg.header.stamp.sec, point_msg.header.stamp.nanosec = divmod(
            int(self.time_at_poked), 1_000_000_000
        )
        point_msg.header.frame_id = "base_link"
        point_msg.point.x = float(self.final_location[0])
        point_msg.point.y = float(self.final_location[1])
        point_msg.point.z = float(self.final_location[2])
        self.time_pub.publish(point_msg)

    def reset_loop(self):
        """Move arm to center staging ready_pose on startup and after each poke completes."""
        if not self.initialized_pose and self.current_joints is not None:
            ready_joints = self.solve_seeded_ik(self.ready_pose)
            if ready_joints is not None:
                self.send_single_trajectory(ready_joints, 1.50)
                self.initialized_pose = True
                self.get_logger().info(
                    f"Moving to startup staging ready pose {self.ready_pose}"
                )
            return

        if not self.busy or self.reset_at_ns is None:
            return

        if self.get_clock().now().nanoseconds < self.reset_at_ns:
            return

        ready_joints = self.solve_seeded_ik(self.ready_pose)
        if ready_joints is not None:
            self.send_single_trajectory(ready_joints, 0.90)

        self.busy = False
        self.reset_at_ns = None


def main(args=None):
    rclpy.init(args=args)
    node = MoveArmAI()

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
