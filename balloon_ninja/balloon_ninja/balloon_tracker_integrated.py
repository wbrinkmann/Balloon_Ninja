"""ROS2 node that has the camera integrated as well as balloon tracking and Kalman filter."""

# TO RUN IN TERMINAL: QT_QPA_PLATFORM=xcb ros2 run balloon_ninja balloon_tracker_integrated --ros-args -p exposure:=20

from datetime import datetime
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

# To help for the camera stuff
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"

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

# Constants for the interception
FIXED_DEPTH_Z = 1.50  # Need to update after calibrated set-up
DEFAULT_Y_STRIKE_M = (
    -0.45
)  # Need to update after calibrated set-up and verfifying how low the arm can reach
MIN_Y_STRIKE_M = -0.80  # The lowest the arm can reasonably go

KALMAN_ACCEL_VAR = 3.5  # This is a constant for the Kalman filter
MIN_SAMPLES_TO_PUBLISH = 4


# Need to get pixels to be in meters - in coordinate.py have the basis for this
def pixels_to_meters(u, v, H):
    """_summary_

    Args:
        u (_type_): _description_
        v (_type_): _description_
        H (_type_): _description_

    Returns:
        _type_: _description_
    """
    if H is None:
        return None
    world_pt = pixel_to_world(
        u, v, H
    )  # World point, but this doesn't include Z which needed for other calcs
    if world_pt is None:
        return None
    x_m, y_m = world_pt
    return np.array([float(x_m), float(y_m), FIXED_DEPTH_Z])


class BalloonTrackerNode(Node):
    """_summary_

    Args:
        Node (_type_): _description_
    """

    def __init__(self):
        super().__init__("balloon_tracker_integrated")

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
        self.default_y_strike = float(self.get_parameter("y_strike").value)

        # Double check these variables
        self.nominal_dt = 1.0 / max(self.fps, 1.0)
        self.sample_count = 0  # to update
        self.frame_idx = 0  # which frame in
        self.running = True

        # For balloon purposes
        self.w = None
        self.h = None
        self.homography_H = None

        # Kalman filter state and matrices, defining variables needed for it
        self.x = None
        self.P = np.diag([0.05, 0.05, 0.05, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0])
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

        # Open V4L2 camera capture
        self.cap = self.open_camera()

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

    def open_camera(self):
        """_summary_

        Raises:
            RuntimeError: _description_

        Returns:
            _type_: _description_
        """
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
        pt_msg = PointStamped()  # Where info from
        pt_msg.header.stamp = (
            self.impact_stamp
        )  # Time update - wll need to manually calculate time
        pt_msg.header.frame_id = "base_link"  # for arm?
        # Positions
        pt_msg.point.x = float(self.target_position[0])
        pt_msg.point.y = float(self.target_position[1])
        pt_msg.point.z = float(self.target_position[2])
        self.intended_loc_pub.publish(pt_msg)

    # Now tie everything in together - the camera capture, filter, and prediciton
    def tracking_loop(self):
        """_summary_"""
        max_lost_in_sec = 0.15  # amount of time balloon is allowed to be not detected before just resetting
        y_strike_step = (
            0.10  # lowers the strike height by 10cm each time expected arm is late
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

            # UPDATEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEEeeee

            # Check that it is actually calibrated (homography value)
            if self.homography_H is None and (
                self.frame_idx % 5 == 0
            ):  # every 5th frame
                print("Not calibrated")
                # Keep going until calibrated
                corners = detect_checkerboard(frame)
                if corners is not None:
                    new_H = calculate_homography(corners)
                    if new_H is not None:
                        self.homography_H = new_H
                        self.get_logger().info("Calibrated")
            else:
                print("Calibrated")
                self.get_logger().info("Calibrated")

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
                z_meas = pixels_to_meters(u, v, self.homography_H)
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
                            0.0,
                            0.0,
                            0.0,
                            -4.0,
                            0.0,
                        ],
                        dtype=float,
                    )
                    self.sample_count = 1
                else:
                    x_pred, P_pred = predict(self.x, self.P, F, Q)
                    self.x, self.P = update(x_pred, P_pred, z_meas, self.H, self.R)
                    self.sample_count += 1
                self.last_seen = current_sec
            elif self.x is not None:
                if (current_sec - self.last_seen) > max_lost_in_sec:
                    self.x = None
                    self.P = np.diag([0.05, 0.05, 0.05, 2.0, 2.0, 2.0, 5.0, 5.0, 5.0])
                    self.sample_count = 0
                    self.y_strike = self.default_y_strike
                    self.arm_expected_time = None
                else:
                    self.x, self.P = predict(self.x, self.P, F, Q)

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
                            f"Arm too slow for current height, lowering the interception height {self.y_strike:.2f}m"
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

                        if self.show_ui:
                            cv2.putText(
                                display,
                                f"Target: X={hit_pt[0]:+.2f}m Y={hit_pt[1]:+.2f}m in {t_rem:.2f}s",
                                (10, self.h - 20),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6,
                                (0, 0, 255),
                                2,
                            )

            if self.show_ui:
                cal_str = (
                    "Calibrated" if self.homography_H is not None else "Not calibrated"
                )
                color = (0, 255, 0) if self.homography_H is not None else (0, 0, 255)
                cv2.putText(
                    display,
                    f"{cal_str} | dets={len(valid_detections)} n={self.sample_count}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    color,
                    2,
                )
                with self.ui_lock:
                    self.latest_display = display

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
