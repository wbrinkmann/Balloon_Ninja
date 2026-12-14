"""ROS2 node that has the camera integrated as well as balloon tracking and Kalman filter."""

# TO RUN IN TERMINAL: QT_QPA_PLATFORM=xcb ros2 run balloon_ninja balloon_tracker_integrated --ros-args -p exposure:=20

import os
from pathlib import Path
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

os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"

from balloon_ninja.scripts.Kalman_Filter import (
    get_F_3d,
    get_H_3d,
    get_Q_3d,
    get_R_3d,
    predict,
    predict_intercept,
    update,
)
from balloon_ninja.scripts.machine_vision.arm_calibration import world_to_arm
from balloon_ninja.scripts.machine_vision.coordinate_plane import (
    calculate_homography,
    detect_checkerboard,
    pixel_to_world,
)
from balloon_ninja.scripts.machine_vision.detect_balloon import detect_balloons
from balloon_ninja.scripts.machine_vision.visualizations import draw_balloons

FIXED_ARM_X = 0.35
DEFAULT_Y_STRIKE_M = 0.42
MIN_Y_STRIKE_M = (
    0.30  # <--- CHANGED: keep >= 0.30 m so arm clears table & stays in valid IK zone
)

KALMAN_ACCEL_VAR = 0.7
MIN_SAMPLES_TO_PUBLISH = 2
CALIB_PATH = Path(__file__).resolve().parent / "arm_calibration.npz"


def pixels_to_robot_frame_meters(u, v, H, H2):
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

    def __init__(self):
        super().__init__("balloon_tracker_integrated_new")

        self.declare_parameter("device", "/dev/video4")
        self.declare_parameter("width", 640)
        self.declare_parameter("height", 480)
        self.declare_parameter("fps", 30.0)
        self.declare_parameter("exposure", 20)
        self.declare_parameter("rotate_90", True)
        self.declare_parameter("show_ui", True)
        self.declare_parameter("y_strike", DEFAULT_Y_STRIKE_M)

        self.device = str(self.get_parameter("device").value)
        self.width = int(self.get_parameter("width").value)
        self.height = int(self.get_parameter("height").value)
        self.fps = float(self.get_parameter("fps").value)
        self.exposure = int(self.get_parameter("exposure").value)
        self.rotate_90 = bool(self.get_parameter("rotate_90").value)
        self.show_ui = bool(self.get_parameter("show_ui").value)
        self.default_y_strike = DEFAULT_Y_STRIKE_M

        self.nominal_dt = 1.0 / max(self.fps, 1.0)
        self.sample_count = 0
        self.frame_idx = 0
        self.running = True
        self.extra_time = 0

        self.w = None
        self.h = None
        self.homography_H = None
        self.arm_H2 = None
        self.H_total_inv = None

        if os.path.exists(CALIB_PATH):
            data = np.load(CALIB_PATH)
            if "H" in data and "H2" in data:
                self.homography_H = data["H"]
                self.arm_H2 = data["H2"]
                self.H_total_inv = np.linalg.inv(self.homography_H) @ self.arm_H2
                self.get_logger().info(f"Loaded H and H2 from {CALIB_PATH}")

        self.x = None
        self.P = np.diag([0.02, 0.02, 0.02, 0.15, 0.5, 0.05, 0.1, 0.5, 0.1])
        self.H = get_H_3d()
        self.R = get_R_3d(0.015**2, 0.03**2)

        self.last_time = None
        self.last_seen = None
        self.target_position = None
        self.impact_stamp = None

        self.y_strike = self.default_y_strike
        self.arm_expected_time = None

        self.intended_loc_pub = self.create_publisher(
            PointStamped, "/intercept_loc", 10
        )
        self.expected_time_sub = self.create_subscription(
            PointStamped, "/expected_time", self.expected_time_callback, 10
        )
        self.matrix_sub = self.create_subscription(
            Float64MultiArray, "/transformation_matrix", self.matrix_callback, 10
        )

        self.cap = self.open_camera()
        print("camera opened")

        self.frame_cond = threading.Condition()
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
        if len(msg.data) >= 18:
            arr = np.asarray(msg.data, dtype=np.float64)
            self.homography_H = arr[:9].reshape(3, 3)
            self.arm_H2 = arr[9:18].reshape(3, 3)
            self.H_total_inv = np.linalg.inv(self.homography_H) @ self.arm_H2
            self.get_logger().info("Received H and H2 from /transformation_matrix")
            if self.cap is None:
                self.cap = self.open_camera()

    def open_camera(self):
        time.sleep(1)
        src = self.device
        cap = cv2.VideoCapture(src, cv2.CAP_V4L2)

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Could not open video source: {src}")

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if isinstance(src, str) and os.path.exists(src):
            ctrls = [
                "auto_exposure=1",
                f"exposure_time_absolute={self.exposure}",
                "power_line_frequency=0",
                "focus_automatic_continuous=0",
            ]
            if self.rotate_90:
                ctrls.append("white_balance_automatic=0")
            for ctrl in ctrls:
                subprocess.run(
                    ["v4l2-ctl", "-d", src, f"--set-ctrl={ctrl}"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )

        for _ in range(5):
            cap.grab()

        return cap

    def capture_loop(self):
        while self.running and rclpy.ok():
            if not self.cap or not self.cap.isOpened():
                time.sleep(0.05)
                continue

            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.005)
                continue

            capture_ros_time = self.get_clock().now()

            if self.rotate_90:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

            with self.frame_cond:
                self.latest_frame = frame
                self.latest_ros_time = capture_ros_time
                self.frame_seq += 1
                self.frame_cond.notify()

    def expected_time_callback(self, msg):
        self.arm_expected_time = Time.from_msg(msg.header.stamp)

    def pub_target(
        self, frame_id="base_link"
    ):  # <--- CHANGED: supports "pre_align" vs "base_link"
        pt_msg = PointStamped()
        pt_msg.header.stamp = (
            Time.from_msg(self.impact_stamp) + Duration(seconds=self.extra_time)
        ).to_msg()
        pt_msg.header.frame_id = frame_id
        pt_msg.point.x = float(self.target_position[2])  # FIXED_ARM_X
        pt_msg.point.y = float(self.target_position[0])  # arm_y
        pt_msg.point.z = float(self.target_position[1])  # arm_z
        self.intended_loc_pub.publish(pt_msg)

    def tracking_loop(self):
        max_lost_in_sec = 0.60  # <--- CHANGED: faster reset between consecutive drops
        y_strike_step = 0.05
        last_processed_seq = 0

        while self.running and rclpy.ok():
            with self.frame_cond:
                while self.frame_seq == last_processed_seq and self.running:
                    self.frame_cond.wait(timeout=0.1)
                if not self.running:
                    break

                frame = self.latest_frame
                ros_time = self.latest_ros_time
                last_processed_seq = self.frame_seq

            self.frame_idx += 1
            self.h, self.w, _ = frame.shape
            current_sec = ros_time.nanoseconds * 1e-9
            display = frame.copy() if self.show_ui else None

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

            detection_list = detect_balloons(frame)
            if self.show_ui:
                display = draw_balloons(display, detection_list, H=self.homography_H)

            valid_detections = [d for d in detection_list if d[0][2] > 0]

            z_meas = None
            if valid_detections:
                (u, v, _), _ = max(valid_detections, key=lambda d: d[0][2])
                z_meas = pixels_to_robot_frame_meters(
                    u, v, self.homography_H, self.arm_H2
                )

            if z_meas is not None:
                if self.x is None:
                    # <--- CHANGED: reset y_strike and arm_expected_time immediately on new detection
                    self.y_strike = self.default_y_strike
                    self.arm_expected_time = None
                    self.x = np.array(
                        [
                            z_meas[0],
                            z_meas[1],
                            z_meas[2],
                            0.0,
                            0.0,  # <--- CHANGED: start at 0.0 so held balloon triggers pre-align first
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
                    self.x[3] = float(np.clip(self.x[3] * 0.5, -0.25, 0.25))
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

            hit_pt = None
            t_rem = None
            is_holding = False

            if (
                z_meas is not None
                and self.x is not None
                and self.sample_count >= MIN_SAMPLES_TO_PUBLISH
            ):
                # <--- CHANGED: Kalman filter visibility while holding balloon before drop!
                # If vertical velocity vy (self.x[4]) is slower than -0.25 m/s, balloon is being held/aimed:
                # pre-align arm horizontally to self.x[0] at default_y_strike before release!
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

                        # <--- CHANGED: single-step check (consumes arm_expected_time so it doesn't cascade to 0.30m in <1ms)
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
                            if hit_pt is not None and t_rem is not None:
                                impact_ros_time = ros_time + Duration(
                                    seconds=float(t_rem)
                                )

                        if hit_pt is not None and t_rem is not None:
                            self.target_position = hit_pt
                            self.impact_stamp = impact_ros_time.to_msg()
                            self.pub_target(frame_id="base_link")

            if self.show_ui:
                is_calibrated = (
                    self.homography_H is not None
                    and self.arm_H2 is not None
                    and self.H_total_inv is not None
                )
                if is_calibrated:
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

                    if hit_pt is not None:
                        u_t, v_t = cv2.perspectiveTransform(
                            np.array([[[hit_pt[0], hit_pt[1]]]], dtype=np.float64),
                            self.H_total_inv,
                        )[0, 0]
                        if 0 <= round(u_t) < self.w and 0 <= round(v_t) < self.h:
                            # <--- CHANGED: orange '+' when pre-aligning (held), red '+' when falling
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
                mode_str = "HOLD/ALIGN" if is_holding else "TRACK"
                vy_str = f" vy={self.x[4]:+.2f}" if self.x is not None else ""

                cv2.putText(
                    display,
                    f"{cal_str} | {mode_str} n={self.sample_count}{vy_str} z_strike={self.y_strike:.2f}m",
                    (10, self.h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    color,
                    2,
                )

                with self.ui_lock:
                    self.latest_display = display

    def destroy_node(self):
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
