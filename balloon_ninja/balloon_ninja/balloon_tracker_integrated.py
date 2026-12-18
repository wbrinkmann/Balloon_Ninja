"""ROS2 node that has the camera integrated as well as balloon tracking and Kalman filter."""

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
MIN_Y_STRIKE_M = (
    0.30  # The lowest strike plane, keep above .30 so it stays clear of table
)

KALMAN_ACCEL_VAR = 0.7  # This is a constant for the Kalman filter
MIN_SAMPLES_TO_PUBLISH = 2
CALIB_PATH = Path(__file__).resolve().parent / "arm_calibration.npz"


# Pixels to robot frame in meters, previously had this in just world
def pixels_to_robot_frame_meters(u, v, H, H2):
    """Have the pixel frame go into robot frame meters."""
    if H is None or H2 is None:
        return None
    world_pt = pixel_to_world(u, v, H)
    if world_pt is None:
        return None
    arm_pt = world_to_arm(world_pt[0], world_pt[1], H2)
    if arm_pt is None:
        return None
    arm_y, arm_z = arm_pt

    return np.array([float(arm_y), float(arm_z), FIXED_ARM_X])


class BalloonTrackerNode(Node):
    """Node that opens the camera, balloon path prediction, and send arm location and expected intercept time.

    Subscribing:
        /transformation_matrix: calibration matrices
        /expected_time: time the arm will reach predicted location
    Publishing:
        /intercept_loc: location and time predicted for the balloon to end up at
    """

    def __init__(self):
        super().__init__("balloon_tracker_integrated")

        # Camera & runtime parameters
        # This is what used to be defined in terminal, or in the Camera node
        # Can be updated if camera changes, now just using LifeCam and that is what parameters set to
        self.declare_parameter(
            "device", "/dev/video4"
        )  # Video 0 is for internal and 4 for external
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter(
            "fps", 30.0
        )  # For some reason often runs at 15, this was an issue at one point
        self.declare_parameter(
            "exposure", 20
        )  # 150 for internal webcam, 20 for LifeCam
        self.declare_parameter(
            "rotate_90", True
        )  # True when using LifeCam because we rotated it 90 degrees because it is a wide camera and needed the extra height not width
        # Show UI
        self.declare_parameter("show_ui", True)  # Sometimes easier to not show the UI
        self.declare_parameter("y_strike", DEFAULT_Y_STRIKE_M)  # Set striking height
        # Be able to call upon declared parameters later in open.camera (also used in calibration)
        self.device = str(self.get_parameter("device").value)
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = float(self.get_parameter("fps").value)
        self.exposure = int(self.get_parameter("exposure").value)
        self.rotate_90 = bool(self.get_parameter("rotate_90").value)
        self.show_ui = bool(self.get_parameter("show_ui").value)
        self.default_y_strike = DEFAULT_Y_STRIKE_M

        # For filter and vision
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
        # homography is coming from calibration
        self.homography_H = None
        self.arm_H2 = None  # for arm
        self.H_total_inv = None  # to show where intercept is on the ui

        # If the calibration node finshes before the transofrmation matrix reaches this node
        # then load from saved path
        # This is really just a redundancy, and also really helpful to not have to recalibrate each time
        if os.path.exists(CALIB_PATH):
            data = np.load(CALIB_PATH)
            if "H" in data and "H2" in data:
                self.homography_H = data["H"]
                self.arm_H2 = data["H2"]
                self.H_total_inv = (
                    np.linalg.inv(self.homography_H) @ self.arm_H2
                )  # need this for UI
                self.get_logger().info(f"Loaded H and H2 from {CALIB_PATH}")

        # Kalman filter state and matrices, defining variables needed for it
        self.x = None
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

        # ROS publishers and subscribers
        # Intercept_loc publishes to the /arm_path node
        self.intended_loc_pub = self.create_publisher(
            PointStamped, "/intercept_loc", 10
        )
        # Expected time is subscribed to from the /arm_path node, the expected time is when the arm should reach
        self.expected_time_sub = self.create_subscription(
            PointStamped, "/expected_time", self.expected_time_callback, 10
        )

        # Subscribe to the calibration node which gives us the transformation matrix
        self.matrix_sub = self.create_subscription(
            Float64MultiArray, "/transformation_matrix", self.matrix_callback, 10
        )

        # Open V4L2 camera capture
        # self.cap = self.open_camera()
        self.cap = self.open_camera()  # opens when transformation matrix is received
        print("camera opened")
        # Threading because previously had lag and decided to try and decouple the UI from intercept_loc, which is likely good practice either way
        self.frame_cond = threading.Condition()
        # keep track of frames and time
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
        """Unpacks the homography matrices from calibration node and opens camera.

        Args:
            msg (std_msgs.msg.Float64MultiArray): Incoming message which has two flattened 3x3 matrices.
        """
        if len(msg.data) >= 18:  # from the transformation matrix message
            arr = np.asarray(msg.data, dtype=np.float64)
            # Need to reshape the data to be usable
            self.homography_H = arr[:9].reshape(3, 3)
            self.arm_H2 = arr[9:18].reshape(3, 3)
            self.H_total_inv = (
                np.linalg.inv(self.homography_H) @ self.arm_H2
            )  # Later for UI - this will only be computed when managed to get from node, as will not exist if loading from path (fixed this in __init__)
            self.get_logger().info("Received H and H2 from /transformation_matrix")
            # now open the camera
            if self.cap is None:
                self.cap = self.open_camera()

    def open_camera(self):
        """Opens the camera with V4L2 video capture.

        Returns:
           cv2.VideoCapture: OpenCV video captur
        """
        # only open camera after camera in calibration node closes (can't have both at same time)

        time.sleep(1)  # Brief pause before camera opens so calibration camera closes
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
        """Keeps grabbing frames from camera, rotates, and tells the tracking thread"""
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
        """Stores the expected time from message from arm_move node

        Args:
            msg (geometry_msgs.msg.PointStamped): incoming message that contains the expected arrival time of arm.
        """
        # Get the message from arm_path for the time expected that the arm will arrive
        self.arm_expected_time = Time.from_msg(msg.header.stamp)

    # Publish the predicted intercept point
    def pub_target(self, frame_id="base_link"):
        """Publishes the predicted intercept point of balloon"""
        pt_msg = PointStamped()  # Where info from
        pt_msg.header.stamp = (
            Time.from_msg(self.impact_stamp) + Duration(seconds=self.extra_time)
        ).to_msg()
        pt_msg.header.frame_id = frame_id  # for arm

        # Positions
        pt_msg.point.x = float(self.target_position[2])  # FIXED_ARM_Z
        pt_msg.point.y = float(self.target_position[0])  # arm_y
        pt_msg.point.z = float(self.target_position[1])  # arm_z
        # if 0.4 < pt_msg.point.y < -0.4:
        self.intended_loc_pub.publish(pt_msg)
        # print("msg success")
        # # else:
        # print("nothing")

    # Now tieing everying together for the camera capture, filter, and prediction
    def tracking_loop(self):
        """Keeps track of the detected balloons, updates the Kalman filter, and publishes intercepts.

        Waits for a new camera frame then can detect balloons in pixel space, projects into the robot coordiantes,
        and uses this to update the Kalman filter. From there if the balloon is held at the top of camera frame it
        will publish a pre-alignment pose (this ensures it has enough move time to also poke). Once the actual drop of
        balloon is detected it predicts the interception point and timestamp. All of this is overlaid in UI thread.
        """

        max_lost_in_sec = 0.60  # amount of time balloon is allowed to be not detected before just resetting, also for reset between consecutive drops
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

            # Detected balloons
            detection_list = detect_balloons(frame)
            # Overlay the detected balloons on UI
            if self.show_ui:
                display = draw_balloons(display, detection_list, H=self.homography_H)

            valid_detections = [
                d for d in detection_list if d[0][2] > 0
            ]  # if colors there which would make it a valid detection,because otherwise it will run through the filter with 0,0,0 and crash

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
                    # Reset the y)strike and _arm_expected_time right away when a new valid detection occurs
                    self.y_strike = self.default_y_strike
                    self.arm_expected_time = None
                    # Initialize 9D state vector, all else defined in init
                    self.x = np.array(
                        [
                            z_meas[0],
                            z_meas[1],
                            z_meas[2],
                            0.0,
                            0.0,  # no longer a value so that we first just hold it before dropping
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
                    self.P = np.diag([0.02, 0.02, 0.02, 0.15, 0.5, 0.05, 0.1, 0.5, 0.1])
                    self.sample_count = 0
                    self.y_strike = self.default_y_strike
                    self.arm_expected_time = None
                else:
                    self.x, self.P = predict(self.x, self.P, F, Q)
            # initialize
            hit_pt = None
            t_rem = None
            is_holding = False

            if (
                z_meas is not None
                and self.x is not None
                and self.sample_count >= MIN_SAMPLES_TO_PUBLISH
            ):
                # Kalman filter visibility so the balloon is held before dropping it
                # In self.x[4] (the vertical velocity) is under -0.25m/s then the balloon is being held
                # Need to make sure to pre-align the balloon at the self.x[0] which aligns it with the y_strike plane before releasing
                if self.x[4] > -0.25 and self.x[1] > self.default_y_strike:
                    is_holding = True
                    hit_pt = np.array([self.x[0], self.default_y_strike, FIXED_ARM_X])
                    self.target_position = hit_pt
                    self.impact_stamp = (ros_time + Duration(seconds=2.0)).to_msg()
                    self.pub_target(frame_id="pre_align")
                else:
                    hit_pt, t_rem, _, _ = predict_intercept(
                        self.x, y_strike=self.y_strike, current_time=current_sec
                    )

                    if hit_pt is not None and t_rem is not None:
                        impact_ros_time = ros_time + Duration(seconds=float(t_rem))

                        if (
                            self.arm_expected_time is not None
                            and impact_ros_time < self.arm_expected_time
                            and self.y_strike > MIN_Y_STRIKE_M
                        ):
                            self.y_strike = max(
                                MIN_Y_STRIKE_M, self.y_strike - y_strike_step
                            )
                            self.arm_expected_time = None
                            self.get_logger().warn(
                                f"Arm too slow for current height, lowering intercept height {self.y_strike:.2f}m"
                            )
                            hit_pt, t_rem, _, _ = predict_intercept(
                                self.x, y_strike=self.y_strike, current_time=current_sec
                            )
                            if hit_pt is None and t_rem is not None:
                                impact_ros_time = ros_time + Duration(
                                    seconds=float(t_rem)
                                )

                        if hit_pt is not None and t_rem is not None:
                            self.target_position = hit_pt
                            self.impact_stamp = impact_ros_time.to_msg()
                            self.pub_target(frame_id="base_link")

                # always have UI overlay
            if self.show_ui:
                is_calibrated = (
                    self.homography_H is not None
                    and self.arm_H2 is not None
                    and self.H_total_inv is not None
                )
                if is_calibrated:
                    # Green horizontal line at self.y_strike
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

                    # Blueish dot is Kalman filter state estimate (self.x[0], self.x[1]) at current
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

                    #  + sign the predicted intercept point (hit_pt), orange during pre-align, red when balloon falling
                    if hit_pt is not None:
                        u_t, v_t = cv2.perspectiveTransform(
                            np.array([[[hit_pt[0], hit_pt[1]]]], dtype=np.float64),
                            self.H_total_inv,
                        )[0, 0]
                        if 0 <= round(u_t) < self.w and 0 <= round(v_t) < self.h:
                            marker_color = (0, 165, 255) if is_holding else (0, 0, 255)
                            cv2.drawMarker(
                                display,
                                (round(u_t), round(v_t)),
                                marker_color,
                                cv2.MARKER_CROSS,
                                24,
                                3,
                            )

                cal_str = "Calibrated" if is_calibrated else "Not calibrated"
                color = (0, 255, 0) if is_calibrated else (0, 0, 255)
                mode_str = (
                    "HOLD/ALIGN" if is_holding else "TRACK"
                )  # in pre-align or actually following, show visually ui
                vx_str = f" vx={self.x[3]:+.2f}" if self.x is not None else ""

                cv2.putText(
                    display,
                    f"{cal_str} | {mode_str} n={self.sample_count}{vx_str} z_strike={self.y_strike:.2f}m",
                    (10, self.h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                )

                with self.ui_lock:
                    self.latest_display = display

    def destroy_node(self):
        """Close the node cleanly"""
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
    """Initializes and runs the BalloonTrackerNode, where the UI can also be initialized."""

    rclpy.init(args=args)
    node = BalloonTrackerNode()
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
