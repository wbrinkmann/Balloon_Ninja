"""arm movement node for balloon tracking and popping - does not use pymoveit2 path planning
because that is not fast enough. Instead uses pymoveit2 inverse kinematics and sets a time
for the path to complete and limits joint rotation to about 80 degrees."""
import rclpy
from rclpy.node import Node
from builtin_interfaces.msg import Duration
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor

from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import JointState

from pymoveit2 import MoveIt2
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
import math

class MoveArm(Node):

    def __init__(self):
        super().__init__("move_arm_tracking")
        # need to have them seperate for JointTrajectory message matching
        self.joint_names = [
            "joint_1",
            "joint_2",
            "joint_3",
            "joint_4",
            "joint_5",
            "joint_6",
        ]

        # For fast inverse kinematics
        self.moveit = MoveIt2(
            node=self,
            joint_names=self.joint_names,
            base_link_name="base_link",
            end_effector_name="tool_frame",
            group_name="arm",
            callback_group=ReentrantCallbackGroup(),
        )

        self.offset_time = 350_000_000  # slight arrival delay, variable to tune, initial at 80_000_000

        # self.orientation = [0,0.7071,0,0.7071] # quaternion of the poker position - gripper is vertical
        self.orientation = [0.5, 0.5, 0.5, 0.5]  # gripper is horizontal

        self.poke_offset = 0.07  # How far away from before poking
        self.ready_pose = [
            0.35 - self.poke_offset,
            0.00,
            0.42,
        ]  # get into the position to then eb able to poke when balloon falls
        # self.ready_pose = [0.35 - self.poke_offset, 0.00, 0.42]

        # Need to keep somewhat safe limits because otherwise trigger errors with Kinova arm
        # self.poking_offset = 0.3  # meters
        self.timing_margin = 0  # seconds, can be safety buffer if needed, tunable
        self.max_joint_speed = 0.9  # rad/s - up to 1
        self.min_move_time = 0.35  # seconds of minimum duration of it moving
        self.poke_thrust_time = 0.20  # seconds for forward poke

        self.final_location = None
        self.staging_location = None
        # self.sub_final_reached = False
        # self.poked = False
        self.intercept_time = None
        self.movement_trajectory = None  # Now holds the JointTrajectory
        # self.poke_trajectory = None
        self.time_at_ready = None
        self.time_at_poked = None
        self.tip_offset = 0.00
        # self.current_pose = None

        # self.added_time = 10  # seconds

        self.time_to_poke = None
        self.lead_time_sec = 0.10  # meet falling balloon on time, tunable
        self.calibration = False
        self.current_joints = None
        self.busy = False  # is it doing something already
        self.reset_at_ns = (
            None  # timestamp when poke and retract finishes so the arm knows to reset
        )
        self.initialized_pose = False  # starting pose
        self.last_prealign_ns = (
            0  # nanoseconds, trying not to spam controller when holding
        )

        # self.target_reached = True
        # self.reachable = False

        # For this one publishing straight to trajectory ourselves, unlike in move_arm_calibration.py
        # This allows it to be daster
        self.traj_pub = self.create_publisher(
            JointTrajectory, "/joint_trajectory_controller/joint_trajectory", 10
        )
        # Also need ot know where joints currently at - subscribing to
        self.joint_sub = self.create_subscription(
            JointState, "/joint_states", self.joint_state_cb, 10
        )

        # Publishing /expected time that the balloon_tracker_integrated subscribes to, check that achievable
        self.time_pub = self.create_publisher(PointStamped, "/expected_time", 10)
        # Receive where needs to send arm to from balloon_tracker_integrated
        self.new_loc_sub = self.create_subscription(
            PointStamped, "/intercept_loc", self.new_loc_process, 10
        )

        self.get_logger().info("move arm tracker node initialized")

        # checks to make sure arm has sent command and command to move has been recieved
        self.create_timer(0.05, self.control_loop)

    def joint_state_cb(self, msg: JointState):
        """callback function for when the joint state of the robot is published
        Args: 
            msg: JointState message from the arm
        """
        if not msg.name or not msg.position:
            return
        # Unpack the message
        pos_map = dict(zip(msg.name, msg.position))
        # From known current arm position store inside self.current_joints, mapping by name because /joint_states is arbitrary
        if all(j in pos_map for j in self.joint_names):
            self.current_joints = [pos_map[j] for j in self.joint_names]

    # Unlike the other move_arm script, we're removing movit.plan() and so trying to use compute_ik
    # Adding in the start_joint_States allows us to tell the solver to pick the solution closest to current pose without too much extra movement
    # We aren't actually fully getting rid of the moveit just not passing it through twice which is what we were doing before
    def solve_seeded_ik(self, position, seed_joints=None):
        """Solves inverse kinematics using pymoveit2 for a given position 
        and tries to keep it as close as possible to the given seed_joint. 
        set to be the current joint configuration if no seed is given. 
        Also filters through the given ik solutions, adjusting angles
        so they do not wrap and rejecting solutions with a large change.
        
        Args:
            position: array [x, y, z] representing where the end effector should end up
            seed_joints: array of the joint angles which the ik formula should start calculating from
            """
        # seeding is just giving the robot planer the intiial configuration. 
        # set to be current joints if nothing is given
        seed = seed_joints if seed_joints is not None else self.current_joints

        # where the joint state is starting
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

        # if solution does not exist return None
        if solution is None or not solution.position:
            return None

        # Store in self.joint_names
        ik_map = dict(zip(solution.name, solution.position))
        if not all(j in ik_map for j in self.joint_names):
            return None

        raw_joints = [ik_map[j] for j in self.joint_names]

        # filters
        ref = seed if seed is not None else self.current_joints
        if ref is not None:
            # adjust joint angles so they don't wrap
            raw_joints = [
                q_ref + ((q_sol - q_ref + math.pi) % (2.0 * math.pi) - math.pi)
                for q_sol, q_ref in zip(raw_joints, ref)
            ]

            # filters out large joint movements
            if (
                self.initialized_pose
                and max(abs(t - c) for t, c in zip(raw_joints, ref)) > 1.4
            ):
                self.get_logger().warning("Rejected the joint potentially pinching")
                return None

        return raw_joints

    # Because we are not using Moveit to generate a path plan, we need to calculate 
    # the segment duration for the arm to move into position
    def compute_segment_duration(
        self, start_joints, end_joints, min_sec: float
    ) -> float:
        """computes the time duration of the segment between the given 
        start and end joints
        
        Args: 
            start_joints: starting joint positions for the segment
            end_joints: ending joint positions for the segment
            min_sec: the minimum seconds that the segment should take 
            
        Returns:
            A float of how long the segment should take in seconds."""
        if start_joints is None:
            return max(min_sec, 0.60)
        max_delta = max(abs(t - c) for t, c in zip(end_joints, start_joints))
        # largest angle change / max joint speed
        return max(
            min_sec, max_delta / self.max_joint_speed
        )  # No joint's average speed should go over 0.9 rad/s

    # Single JointTrajectoryPoint message - avoids repetition which was eating up time
    def make_point(self, joints, time_sec: float) -> JointTrajectoryPoint:
        """Makes a joint trajectory point object, sets velocities to zero so
        that when it starts a new path it is stopped. otherwise joint velocities
        are derived from the time given for the joint to reach its new joint state
        
        Args:
            joints: matrix of joint angles in radians that the robot should move to
            time_sec: time in seconds of the expected time it should take for the robot
                to get to this point. not necessarily always achieved."""
        pt = JointTrajectoryPoint()
        pt.positions = [float(q) for q in joints]
        pt.velocities = [0.0] * len(self.joint_names)
        sec = int(time_sec)
        nanosec = int((time_sec - sec) * 1_000_000_000)
        pt.time_from_start = Duration(sec=sec, nanosec=nanosec)
        return pt

    def new_loc_process(self, msg):
        """recieve and process interception location and time
        
        Args: 
            msg: message from /intercept_loc subscriber"""

        # checks if previous target has been reached before processing next location
        # or if the target is not reachable, process new point and time.
        # Don't interrupt current poke
        if self.busy:
            self.get_logger().error("Currently poking")
            return

        # These bounds keep the arm above the table because tryint to bypass MoveIt's collision avoidance
        self.final_location = [
            max(0.22, min(0.44, msg.point.x - self.tip_offset)),
            max(-0.22, min(0.22, msg.point.y)),
            max(0.30, min(0.58, msg.point.z)),
        ]

        # Send pre_align while balloon held at the top
        is_prealign = msg.header.frame_id == "pre_align"

        # staging_location is the location right before the poke.
        self.staging_location = [
            max(0.18, self.final_location[0] - self.poke_offset),
            self.final_location[1],
            self.final_location[2],
        ]

        current_time = self.get_clock().now().nanoseconds

        # Have decided to add in the pre-align mode which while holding balloon at the top of camera view before dropping
        # it allows the arm to go to staging_location without self.busy being True
        # Then once detects balloon moving, the poke can happen without the arm really having to move sideways again
        if is_prealign:
            # Max once every 0.4s so the arm doesn't throw errors
            if current_time - self.last_prealign_ns < 400_000_000:
                return
            staging_joints = self.solve_seeded_ik(self.staging_location)
            if staging_joints is not None:
                # Have to account for small movements which need to just be ignored unfortunately
                # #nooverwhelming the robot haha
                if self.current_joints is not None:
                    max_delta = max(
                        abs(t - c) for t, c in zip(staging_joints, self.current_joints)
                    )
                    if max_delta < 0.025:
                        return
                move_sec = self.compute_segment_duration(
                    self.current_joints, staging_joints, min_sec=0.60
                )
                traj = JointTrajectory()
                traj.joint_names = list(self.joint_names)
                traj.points.append(self.make_point(staging_joints, move_sec))
                self.traj_pub.publish(traj)
                self.last_prealign_ns = current_time
            return

        # When balloon starts falling, give poke trajectory (3 waypoints)
        self.intercept_time = (
            msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        )
        traj_info = self.find_paths(current_time)
        if traj_info is None:
            return
        (
            self.movement_trajectory,
            stage_arrival_sec,
            poke_arrival_sec,
            retract_arrival_sec,
        ) = traj_info

        # Computer arrival timestamps in
        total_to_poke_ns = int(poke_arrival_sec * 1_000_000_000)

        # find durations - nanoseconds
        self.time_to_poke = total_to_poke_ns
        self.time_at_ready = current_time + int(stage_arrival_sec * 1_000_000_000)
        self.time_at_poked = current_time + total_to_poke_ns + self.timing_margin

        self.publish_expected_time()

        # Stop it if the arm is not gonna finish poke by time balloon gets there

        if (
            not self.calibration
            and self.time_at_poked > self.intercept_time + self.offset_time
        ):
            self.get_logger().warning(
                "There is not enough time to reach this interception"
            )
            print(f"time difference: {self.intercept_time - self.time_at_poked}")
            return

        self.busy = True
        self.reset_at_ns = (
            current_time + int(retract_arrival_sec * 1_000_000_000) + 200_000_000
        ) # dont reset until 2 seconds agter it has retracted back to its staged position
        self.traj_pub.publish(self.movement_trajectory)

        self.get_logger().info(
            f"POKE SEQUENCE -> stage {[round(v, 2) for v in self.staging_location]} @ {stage_arrival_sec:.2f}s, "
            f"thrust {[round(v, 2) for v in self.final_location]} @ {poke_arrival_sec:.2f}s"
        )

    def publish_expected_time(self):
        """publish a point stamped of the expected time that the arm 
        will be in position to poke the balloon
        Args: none, Returns: None"""
        point_msg = PointStamped()

        point_msg.header.stamp.sec, point_msg.header.stamp.nanosec = divmod(
            int(self.time_at_poked), 1_000_000_000
        )

        point_msg.header.frame_id = "base_link"

        point_msg.point.x = self.final_location[0]
        point_msg.point.y = self.final_location[1]
        point_msg.point.z = self.final_location[2]

        self.time_pub.publish(point_msg)
        self.get_logger().info("expected time msg published")

    def find_paths(self, current_time: int):
        """Solve the ik and find joint positions, compute segment durations,
        and create a JointTrajectory object of each of the points:
        staging, striked, and back to staging (retracted).
        
        Args: 
            current_time: integer of time in nanoseconds
            
        Returns:
            traj: JointTrajectory object including each of the 3 points and
                the joint positions they should go to alongs with how long it should take
            stage_arrival_sec: float of seconds when it is expected to be staged
            poke_arrival_sec: float of seconds when it is expected to be poked
            retract_arrival_sec: float of seconds when it is expected to be retracted
        """
        staging_joints = self.solve_seeded_ik(self.staging_location)
        if staging_joints is None:
            self.get_logger().warning(
                f"Staging IK failed for {self.staging_location}"
            )
            return None

        # Wrist needs to take shortest apth forwards for poke
        strike_joints = self.solve_seeded_ik(
            self.final_location, seed_joints=staging_joints
        )
        if strike_joints is None:
            self.get_logger().warning(f"Staging IK failed for {self.final_location}")
            return None
        # Duration based on the max joint speed
        stage_sec = self.compute_segment_duration(
            self.current_joints, staging_joints, min_sec=0.05
        )
        thrust_sec = self.compute_segment_duration(
            staging_joints, strike_joints, min_sec=self.poke_thrust_time
        )
        total_to_poke_sec = stage_sec + thrust_sec

        # How much time to hit final location slightly ahead
        rem_sec = max(
            total_to_poke_sec,
            ((self.intercept_time - current_time) * 1e-9) - self.lead_time_sec,
        )
        stage_arrival_sec = max(stage_sec, rem_sec - thrust_sec)
        poke_arrival_sec = stage_arrival_sec + thrust_sec
        retract_arrival_sec = poke_arrival_sec + 0.45

        traj = JointTrajectory()
        traj.joint_names = list(self.joint_names)
        traj.points.append(self.make_point(staging_joints, stage_arrival_sec))
        traj.points.append(self.make_point(strike_joints, poke_arrival_sec))
        traj.points.append(self.make_point(staging_joints, retract_arrival_sec))

        return traj, stage_arrival_sec, poke_arrival_sec, retract_arrival_sec

    def control_loop(self):
        """checks which movement trajectory the robot should take if any
        and sends the movement command
        Args: None, Returns: None"""
        # Start move and have arm move to center
        if not self.initialized_pose and self.current_joints is not None:
            ready_joints = self.solve_seeded_ik(self.ready_pose)
            if ready_joints is not None:
                traj = JointTrajectory()
                traj.joint_names = list(self.joint_names)
                traj.points.append(self.make_point(ready_joints, 1.50))
                self.traj_pub.publish(traj)
                self.initialized_pose = True
                self.get_logger().info(
                    f"Moving to starting, ready pose {self.ready_pose}"
                )
            return

        # Wait until both poke and retraction finishes
        if not self.busy or self.reset_at_ns is None:
            return

        if self.get_clock().now().nanoseconds < self.reset_at_ns:
            return

        # Return to center position and prepare for next balloon
        ready_joints = self.solve_seeded_ik(self.ready_pose)
        if ready_joints is not None:
            traj = JointTrajectory()
            traj.joint_names = list(self.joint_names)
            traj.points.append(self.make_point(ready_joints, 0.90))
            self.traj_pub.publish(traj)

        self.busy = False
        self.reset_at_ns = None
        self.get_logger().info("Poke movement completed; returned to ready pose")


def main(args=None):
    """Initializes a node, runs it, and cleans up after termination.
    Input: args(list) -- list of arguments to pass into rclpy. Default None.
    """
    rclpy.init(args=args)  # Initialize communication with ROS
    node = MoveArm()  # Create our Node

    # so that we can process MoveIt responses
    # This move_arm has 4 threads (/joint_states, /intercept_loc, compute_ik, and control_loop need run same time)
    executor = MultiThreadedExecutor(num_threads=4)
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
