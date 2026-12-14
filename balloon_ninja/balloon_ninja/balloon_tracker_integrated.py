"""ROS2 node that has the camera integrated as well as balloon tracking and Kalman filter."""

# TO RUN IN TERMINAL: QT_QPA_PLATFORM=xcb ros2 run balloon_ninja balloon_tracker_integrated --ros-args -p exposure:=20

import os
import subprocess
import threading
import time
import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from std_msgs.msg import Float64MultiArray
from pathlib import Path

# To help for the camera stuff
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"

# Update for it to output in the robot frame and not the world frame from the calibration script

# Functions needed from other scripts
from balloon_ninja.scripts.Kalman_Filter import (
    get_F_3d,
    get_H_3d,
    get_Q_3d,
    get_R_3d,
    predict,
    predict_intercept,
    update,
)
from balloon_ninja.scripts.machine_vision.coordinate_plane import (
    calculate_homography,
    detect_checkerboard,
    pixel_to_world,
)
from balloon_ninja.scripts.machine_vision.detect_balloon import detect_balloons
from balloon_ninja.scripts.machine_vision.visualizations import draw_balloons
from balloon_ninja.scripts.machine_vision.arm_calibration import world_to_arm

# Anything that is a distance, unless otherwise specified is in meters

# Constants for the interception
# Assumption in FIXED_ARM_X is that balloon blown up has a diameter large enough where this being fixed doesn't make a huge difference
FIXED_ARM_X = 0.35  # Bascially what FIXED_DEPTH_Z used to be - Forward X in base_link where balloon falls - needs to match ARM_POINTS x - this is also a little funky
# FIXED_DEPTH_Z = 1.50  # Need to update after calibrated set-up - no longer need?
DEFAULT_Y_STRIKE_M = 0.42  # Need to update after calibrated set-up and verfifying how low the arm can reach
MIN_Y_STRIKE_M = 0.30  # The lowest strike plane

KALMAN_ACCEL_VAR = 0.7  # This is a constant for the Kalman filter
MIN_SAMPLES_TO_PUBLISH = 2
CALIB_PATH = Path(__file__).resolve().parent / "arm_calibration.npz"


# Pixels to robot frame in meters, previously had this in just world
def pixels_to_robot_frame_meters(u, v, H, H2):
    if H is None or H2 is None:
        return None
    world_pt = pixel_to_world(u, v, H)
    if world_pt is None:
        return None
    arm_pt = world_to_arm(world_pt[0], world_pt[1], H2)
    if arm_pt is None:
        return None
    arm_y, arm_z = (
        arm_pt  # still not sure if the logic for x is sound - this is from arm_calibration.py
    )
    return np.array([float(arm_y), float(arm_z), FIXED_ARM_X])


class BalloonTrackerNode(Node):
    """_summary_

    Args:
        Node (_type_): _description_
    """

    def __init__(self):
        super().__init__("balloon_tracker_integrated")

        # Can honestly clean this up because we're just using one set-up

        # Camera & runtime parameters
        # This is what used to be defined in terminal, or in the Camera node
        # Needs to be updated based on camera specs
        self.declare_parameter(
            "device", "/dev/video4"
        )  # Video 0 is for internal and 4 for external
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("fps", 30.0)  # For some reason often runs at 15
        self.declare_parameter(
            "exposure", 20
        )  # 150 for internal webcam, 20 for LifeCam
        self.declare_parameter(
            "rotate_90", True
        )  # True when using LifeCam because we rotated it 90 degrees

        # POTENTIALLY DELETE SHOW UI
        self.declare_parameter("show_ui", True)  # Sometimes easier to not show the UI
        self.declare_parameter("y_strike", DEFAULT_Y_STRIKE_M)  # Set striking height

        # Be able to call upon the declared parameters
        self.device = str(self.get_parameter("device").value)
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = float(self.get_parameter("fps").value)
        self.exposure = int(self.get_parameter("exposure").value)
        self.rotate_90 = bool(self.get_parameter("rotate_90").value)
        self.show_ui = bool(self.get_parameter("show_ui").value)
        self.default_y_strike = DEFAULT_Y_STRIKE_M

        # Double check these variables
        self.nominal_dt = 1.0 / max(self.fps, 1.0)
        self.sample_count = 0  # to update
        self.frame_idx = 0  # which frame in
        self.running = True

        self.extra_time = (
            0  # seconds, added time to stamp to try and give arm enough time
        )

        # For balloon purposes
        self.w = None
        self.h = None
        self.homography_H = None
        self.arm_H2 = None  # for arm
        self.H_total_inv = None  # to show where intercept is on the ui

        # If the calibration node finshes before the transofrmation matrix reaches this node
        # then load from saved path
        # This is really just a redundancy
        if os.path.exists(CALIB_PATH):
            data = np.load(CALIB_PATH)
            if "H" in data and "H2" in data:
                self.homography_H = data["H"]
                self.arm_H2 = data["H2"]
                self.H_total_inv = np.linalg.inv(self.homography_H) @ self.arm_H2
                self.get_logger().info(f"Loaded H and H2 from {CALIB_PATH}")

        # Kalman filter state and matrices, defining variables needed for it
        self.x = None
        # self.P = np.diag([0.05, 0.05, 0.05, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0])
        self.P = np.diag([0.02, 0.02, 0.02, 0.15, 0.5, 0.05, 0.1, 0.5, 0.1])
        self.H = get_H_3d()
        self.R = get_R_3d(0.015**2, 0.03**2)

        # When the balloon was last seen (time and location)
        self.last_time = None
        self.last_seen = None
        self.target_position = None  # Where should be
        self.impact_stamp = None  # When it should be there

        # At what height the strike should occur
        self.y_strike = self.default_y_strike
        self.arm_expected_time = (
            None  # This is needed to double check it will reach in time
        )

        # Previously had a csv section output to keep track and test, but not wanted for integration

        # ROS publishers and subscribers

        # Intercept_loc publishes to the /arm_path node
        self.intended_loc_pub = self.create_publisher(
            PointStamped, "/intercept_loc", 10
        )
        # Expected time is subscribed to from the /arm_path node, the expected time is when the arm should reach (maybe rename this??)
        self.expected_time_sub = self.create_subscription(
            PointStamped, "/expected_time", self.expected_time_callback, 10
        )

        # Subscribe to the calibration node
        self.matrix_sub = self.create_subscription(
            Float64MultiArray, "/transformation_matrix", self.matrix_callback, 10
        )

        wait = False
        if wait:
            self.cap = None
        else:
            self.cap = self.open_camera()
            print("camera opened")

        # Open V4L2 camera capture
        # self.cap = self.open_camera() #- opens when transformation matrix is received.

        # Threading because previously had lag and decided to try and decouple the UI from intercept_loc, which is likely good practice either way

        self.frame_cond = (
            threading.Condition()
        )  # Allows certain things to have happened before continuing
        self.latest_frame = None
        self.latest_ros_time = None
        self.frame_seq = 0

        self.ui_lock = threading.Lock()
        self.latest_display = None

        self.capture_thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.tracking_thread = threading.Thread(target=self.tracking_loop, daemon=True)
        self.capture_thread.start()
        self.tracking_thread.start()

        self.get_logger().info(
            f"BalloonTrackerIntegrated started on {self.device} ({self.width}x{self.height} @ {self.fps:.0f}Hz, "
            f"exp={self.exposure}, rotate_90={self.rotate_90})"
        )

    def matrix_callback(self, msg):
        """_summary_

        Args:
            msg (_type_): _description_
        """
        if len(msg.data) >= 18:  # from the transformation matrix message
            arr = np.asarray(msg.data, dtype=np.float64)
            # Need to reshape the data to be usable
            self.homography_H = arr[:9].reshape(3, 3)
            self.arm_H2 = arr[9:18].reshape(3, 3)
            self.H_total_inv = (
                np.linalg.inv(self.homography_H) @ self.arm_H2
            )  # Later for UI - this will only be computed when managed to get from node, as will not exist if loading from path
            self.get_logger().info("Received H and H2 from /transformation_matrix")
            # now open the camera
            if self.cap is None:
                self.cap = self.open_camera()

    def open_camera(self):
        """_summary_

        Raises:
            RuntimeError: _description_

        Returns:
            _type_: _description_
        """
        # # only open camera after camera in calibration node closes (can't have both at same time)
        # if self.homography_H is None or self.arm_H2 is None:
        #     self.get_logger().info(
        #         "Waiting for /transformation_matrix before opening camera"
        #     )
        #     return None

        time.sleep(1)  # Brief pause before camera opens so calibration camera closes

        # source the camera and capture
        # some code taken from original visualize_detectory.py code

        src = self.device
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video source: {src}")

        # Set properties for processing (some of this used to be done in terminal)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # If device path exists, apply V4L2 manual exposure and other controls
        if isinstance(src, str) and os.path.exists(src):
            # Tune these values as needed
            ctrls = [
                "auto_exposure=1",
                f"exposure_time_absolute={self.exposure}",
                "power_line_frequency=0",
                "focus_automatic_continuous=0",
            ]
            # Only lock white balance on external LifeCam (can still tune this), the internal webcam auto-balance room lighting (kinda)
            if self.rotate_90:  # This checks LifeCam in use
                ctrls.append("white_balance_automatic=0")
            for ctrl in ctrls:
                subprocess.run(
                    ["v4l2-ctl", "-d", src, f"--set-ctrl={ctrl}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )

        # Get rid of first few frames (buffer)
        for _ in range(5):
            cap.grab()

        return cap

    # Continuously capture the frames
    def capture_loop(self):
        """_summary_"""
        # First need to make sure something is actually being captured and ros running
        while self.running and rclpy.ok():
            if not self.cap or not self.cap.isOpened():
                # wait and continue (try again basically)
                time.sleep(0.05)
                continue

            # get the frame and
            ok, frame = (
                self.cap.read()
            )  # actually check what's inside the captured frame - returns the pixel values or none
            if not ok:  # If nothing captured
                time.sleep(
                    0.005
                )  # small glitch, unlike in visualizer so don't completely exit
                continue

            # If succesful, need to know time of frame being captured
            capture_ros_time = self.get_clock().now()

            # Why did we decide to mount it rotated? Because it's a wide camera and we care more about the height
            if self.rotate_90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            # Update
            with self.frame_cond:
                self.latest_frame = frame
                self.latest_ros_time = capture_ros_time
                self.frame_seq += 1
                self.frame_cond.notify()  # Threading logic

    def expected_time_callback(self, msg):
        """_summary_

        Args:
            msg (_type_): _description_
        """
        # Get the message from arm_path for the time expected that the arm will arrive
        self.arm_expected_time = Time.from_msg(msg.header.stamp)

    # Publish the predicted intercept point
    def pub_target(self):
        """_summary_"""
        pt_msg = PointStamped()  # Where info from
        # pt_msg.header.stamp = (
        #     self.impact_stamp + Duration(seconds=self.extra_time)
        #     ).to_msg() # Time update - wll need to manually calculate time
        pt_msg.header.stamp = (
            Time.from_msg(self.impact_stamp) + Duration(seconds=self.extra_time)
        ).to_msg()
        pt_msg.header.frame_id = "base_link"  # for arm
        # Positions - OLD
        # pt_msg.point.x = float(self.target_position[0])
        # pt_msg.point.y = float(self.target_position[1])
        # pt_msg.point.z = float(self.target_position[2])

        # Again, need to double check the x logic for the arm
        pt_msg.point.x = float(self.target_position[2])  # FIXED_ARM_Z
        pt_msg.point.y = float(self.target_position[0])  # arm_y
        pt_msg.point.z = float(self.target_position[1])  # arm_z
        # if 0.4 < pt_msg.point.y < -0.4:
        self.intended_loc_pub.publish(pt_msg)
        # print("msg success")
        # # else:
        # print("nothing")

    # Now tie everything in together - the camera capture, filter, and prediciton
    def tracking_loop(self):
        """_summary_"""
        max_lost_in_sec = 1.00  # amount of time balloon is allowed to be not detected before just resetting
        y_strike_step = (
            0.05  # lowers the strike height by 5cm each time expected arm is late
        )

        last_processed_seq = 0

        while self.running and rclpy.ok():
            # Have to deal with threading
            with self.frame_cond:
                while self.frame_seq == last_processed_seq and self.running:
                    self.frame_cond.wait(timeout=0.1)
                # new frame
                if not self.running:
                    break

                frame = self.latest_frame
                ros_time = self.latest_ros_time  # Know the timestamp
                last_processed_seq = self.frame_seq

            self.frame_idx += 1
            self.h, self.w, _ = (
                frame.shape
            )  # from incoming frame know height and width - could potentially fix?
            current_sec = ros_time.nanoseconds * 1e-9
            display = (
                frame.copy() if self.show_ui else None
            )  # To allow the ui to have a frame to work with

            # Should be calculating dt, F, and Q each frame
            dt = (
                (current_sec - self.last_time)
                if self.last_time is not None
                else self.nominal_dt
            )
            if dt <= 0.0 or dt > 1.0:
                dt = self.nominal_dt
            self.last_time = current_sec

            F = get_F_3d(dt)
            Q = get_Q_3d(dt, accel_var=KALMAN_ACCEL_VAR)

            # Homography now comes from other scripts

            # detected balloons
            detection_list = detect_balloons(frame)
            # overlay the detected balloons
            if self.show_ui:
                display = draw_balloons(display, detection_list, H=self.homography_H)

            valid_detections = [
                d for d in detection_list if d[0][2] > 0
            ]  # if colors there which would make it a valid detection,because otherwise it will run through the filter with 0,0,0

            z_meas = None  # to store measured
            # Right now only doing one balloon, so doing the 'best' valid detection (need it in meters and then storing in z_meas)
            if valid_detections:
                (u, v, _), _ = max(valid_detections, key=lambda d: d[0][2])
                z_meas = pixels_to_robot_frame_meters(
                    u, v, self.homography_H, self.arm_H2
                )
            # Now the actual Filter implementation, update and publishing
            if z_meas is not None:
                if self.x is None:
                    # Initialize 9D state vector, all else defined in init
                    self.x = np.array(
                        [
                            z_meas[0],
                            z_meas[1],
                            z_meas[2],
                            0.0,
                            -0.7,  # match filter
                            0.0,
                            0.0,
                            0.0,
                            0.0,
                        ],
                        dtype=float,
                    )
                    self.sample_count = 1
                else:
                    x_pred, P_pred = predict(self.x, self.P, F, Q)
                    self.x, self.P = update(x_pred, P_pred, z_meas, self.H, self.R)
                    # self.x[3] *= 0.7  # dampen horizontal
                    self.x[3] = float(
                        np.clip(self.x[3] * 0.5, -0.25, 0.25)
                    )  # caping how much can go sideways
                    self.x[6:9] = 0.0
                    self.sample_count += 1
                self.last_seen = current_sec
            elif self.x is not None:
                if (current_sec - self.last_seen) > max_lost_in_sec:
                    self.x = None
                    # self.P = np.diag([0.05, 0.05, 0.05, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0])
                    self.P = np.diag([0.02, 0.02, 0.02, 0.15, 0.5, 0.05, 0.1, 0.5, 0.1])
                    self.sample_count = 0
                    self.y_strike = self.default_y_strike
                    self.arm_expected_time = None
                else:
                    self.x, self.P = predict(self.x, self.P, F, Q)
            # initialize
            hit_pt = None
            t_rem = None

            if (
                z_meas is not None
                and self.x is not None
                and self.sample_count >= MIN_SAMPLES_TO_PUBLISH
            ):
                hit_pt, t_rem, _, _ = predict_intercept(
                    self.x, y_strike=self.y_strike, current_time=current_sec
                )

                if hit_pt is not None and t_rem is not None:
                    impact_ros_time = ros_time + Duration(seconds=float(t_rem))

                    while (
                        self.arm_expected_time is not None
                        and impact_ros_time < self.arm_expected_time
                        and self.y_strike > MIN_Y_STRIKE_M
                    ):
                        self.y_strike = max(
                            MIN_Y_STRIKE_M, self.y_strike - y_strike_step
                        )
                        self.get_logger().warn(
                            f"Arm too slow for current height, lowering intercept height {self.y_strike:.2f}m"
                        )
                        hit_pt, t_rem, _, _ = predict_intercept(
                            self.x, y_strike=self.y_strike, current_time=current_sec
                        )
                        if hit_pt is None or t_rem is None:
                            break
                        impact_ros_time = ros_time + Duration(seconds=float(t_rem))

                    if hit_pt is not None and t_rem is not None:
                        self.target_position = hit_pt
                        self.impact_stamp = impact_ros_time.to_msg()
                        self.pub_target()

                # always have UI overlay
            if self.show_ui:
                is_calibrated = (
                    self.homography_H is not None
                    and self.arm_H2 is not None
                    and self.H_total_inv is not None
                )
                if is_calibrated:
                    # Green horizontal strike line at self.y_strike
                    _, v_s = cv2.perspectiveTransform(
                        np.array([[[0.0, self.y_strike]]], dtype=np.float64),
                        self.H_total_inv,
                    )[0, 0]
                    if 0 <= round(v_s) < self.h:
                        cv2.line(
                            display,
                            (0, round(v_s)),
                            (self.w, round(v_s)),
                            (0, 255, 0),
                            2,
                        )

                    # Yellow dot is the raw z_meas
                    if z_meas is not None:
                        u_raw, v_raw = cv2.perspectiveTransform(
                            np.array([[[z_meas[0], z_meas[1]]]], dtype=np.float64),
                            self.H_total_inv,
                        )[0, 0]
                        if 0 <= round(u_raw) < self.w and 0 <= round(v_raw) < self.h:
                            cv2.circle(
                                display,
                                (round(u_raw), round(v_raw)),
                                5,
                                (0, 255, 255),
                                -1,
                            )

                    # Blueish dot is Kalman filter state estimate (self.x[0], self.x[1])
                    if self.x is not None:
                        u_kf, v_kf = cv2.perspectiveTransform(
                            np.array([[[self.x[0], self.x[1]]]], dtype=np.float64),
                            self.H_total_inv,
                        )[0, 0]
                        if 0 <= round(u_kf) < self.w and 0 <= round(v_kf) < self.h:
                            cv2.circle(
                                display,
                                (round(u_kf), round(v_kf)),
                                7,
                                (255, 255, 0),
                                -1,
                            )

                    # Red '+' is the predicted intercept point (hit_pt) - cna compare to Kalman output
                    if hit_pt is not None:
                        u_t, v_t = cv2.perspectiveTransform(
                            np.array([[[hit_pt[0], hit_pt[1]]]], dtype=np.float64),
                            self.H_total_inv,
                        )[0, 0]
                        if 0 <= round(u_t) < self.w and 0 <= round(v_t) < self.h:
                            cv2.drawMarker(
                                display,
                                (round(u_t), round(v_t)),
                                (0, 0, 255),
                                cv2.MARKER_CROSS,
                                24,
                                3,
                            )

                cal_str = "Calibrated" if is_calibrated else "Not calibrated"
                color = (0, 255, 0) if is_calibrated else (0, 0, 255)
                vx_str = f" vx={self.x[3]:+.2f}" if self.x is not None else ""

                cv2.putText(
                    display,
                    f"{cal_str} | dets={len(valid_detections)} n={self.sample_count}{vx_str} z_strike={self.y_strike:.2f}m",
                    (10, self.h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

                with self.ui_lock:
                    self.latest_display = display

            #             if self.show_ui and self.H_total_inv is not None:
            #                 # Green horizontal strike line at self.y_strike
            #                 _, v_strike = cv2.perspectiveTransform(
            #                     np.array([[[0.0, self.y_strike]]], dtype=np.float64),
            #                     self.H_total_inv,
            #                 )[0, 0]
            #                 if 0 <= round(v_strike) < self.h:
            #                     cv2.line(
            #                         display,
            #                         (0, round(v_strike)),
            #                         (self.w, round(v_strike)),
            #                         (0, 255, 0),
            #                         2,
            #                     )

            #                 # Blue dot at current Kalman filter estimate (arm_y, arm_z)
            #                 if self.x is not None:
            #                     u_kf, v_kf = cv2.perspectiveTransform(
            #                         np.array(
            #                             [[[self.x[0], self.x[1]]]], dtype=np.float64
            #                         ),
            #                         self.H_total_inv,
            #                     )[0, 0]
            #                     if (
            #                         0 <= round(u_kf) < self.w
            #                         and 0 <= round(v_kf) < self.h
            #                     ):
            #                         cv2.circle(
            #                             display,
            #                             (round(u_kf), round(v_kf)),
            #                             7,
            #                             (255, 0, 0),
            #                             -1,
            #                         )
            #                     # Red target to show where supposed to hit
            #                     u_t, v_t = cv2.perspectiveTransform(
            #                         np.array(
            #                             [[[hit_pt[0], hit_pt[1]]]], dtype=np.float64
            #                         ),
            #                         self.H_total_inv,
            #                     )[0, 0]
            #                     cv2.drawMarker(
            #                         display,
            #                         (round(u_t), round(v_t)),
            #                         (0, 0, 255),
            #                         cv2.MARKER_CROSS,
            #                         24,
            #                         3,
            #                     )

            # if self.show_ui:
            #     is_calibrated = (
            #         self.homography_H is not None and self.arm_H2 is not None
            #     )
            #     cal_str = "Calibrated" if is_calibrated else "Not calibrated"
            #     color = (0, 255, 0) if is_calibrated else (0, 0, 255)
            #     cv2.putText(
            #         display,
            #         f"{cal_str} | dets={len(valid_detections)} n={self.sample_count}",
            #         (10, 30),
            #         cv2.FONT_HERSHEY_SIMPLEX,
            #         0.6,
            #         color,
            #         2,
            #     )

            #     with self.ui_lock:
            #         self.latest_display = display

    def destroy_node(self):
        """_summary_"""
        self.running = False
        with self.frame_cond:
            self.frame_cond.notify_all()
        if hasattr(self, "capture_thread"):
            self.capture_thread.join(timeout=1.0)
        if hasattr(self, "tracking_thread"):
            self.tracking_thread.join(timeout=1.0)
        if hasattr(self, "cap") and self.cap is not None:
            self.cap.release()
        super().destroy_node()


def main(args=None):
    """_summary_

    Args:
        args (_type_, optional): _description_. Defaults to None.
    """
    rclpy.init(args=args)
    node = BalloonTrackerNode()

    # Threading things I don't fully understand - need to look back at
    # Premise is to keep it all going
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        if node.show_ui:
            cv2.namedWindow("Balloon Tracker Integrated", cv2.WINDOW_NORMAL)
            while rclpy.ok() and node.running:
                with node.ui_lock:
                    frame_to_show = node.latest_display
                    node.latest_display = None
                if frame_to_show is not None:
                    cv2.imshow("Balloon Tracker Integrated", frame_to_show)
                if (cv2.waitKey(15) & 0xFF) == ord("q"):
                    break
        else:
            spin_thread.join()
    except KeyboardInterrupt:
        pass
    finally:
        node.running = False
        executor.shutdown()
        if node.show_ui:
            cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
