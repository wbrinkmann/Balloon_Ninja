"""ROS2 publisher node for balloon tracking and intercept prediction"""

# add in expected_time which comes from /arm_path to sanity check to make sure the
# arm reaches the intercept location in time. If not, then intercept_loc needs to change

import os
import cv2
import rclpy
from rclpy.node import Node
from rclpy.time import Time
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge  # For using ros and OpenCV
from rclpy.duration import Duration
import numpy as np
from sensor_msgs.msg import Image

# From neato soccer code to help with pop-up window
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"

# Import relevant files
from balloon_ninja.scripts.machine_vision.detect_balloon import detect_balloons
from balloon_ninja.scripts.Kalman_Filter import (
    get_F_3d,
    get_H_3d,
    get_Q_3d,
    get_R_3d,
    predict,
    predict_intercept,
    update,
)

from balloon_ninja.scripts.machine_vision.detect_balloon import detect_balloons
from balloon_ninja.scripts.machine_vision.visualizations import (
    draw_balloons,
    draw_checkerboard,
)
from balloon_ninja.scripts.machine_vision.coordinate_plane import (
    calculate_homography,
    detect_checkerboard,
    pixel_to_world,
)

# NEED TO UDPATE AFTER MATTHEW CODE UPDATE
FIXED_DEPTH_Z = 1.50
FOCAL_LENGTH_PX = 600.0
DEFAULT_Y_STRIKE_M = -0.45  # This is the height we hope it strikes at
MIN_Y_STRIKE_M = -0.80  # This is the lowest the arm can reach (safe) - UDPATE


# THIS NEEDS TO BE UDPATED AFTER MATTHEW PUSHED CODE
# def pixels_to_meters(u, v, w, h):
#     x_m = ((u - w / 2.0) * FIXED_DEPTH_Z) / FOCAL_LENGTH_PX
#     y_m = ((h / 2.0 - v) * FIXED_DEPTH_Z) / FOCAL_LENGTH_PX
#     return np.array([x_m, y_m, FIXED_DEPTH_Z])


# Updated with the homography_H from the /main folder
# def pixels_to_meters(u, v, H):
#     x_m, y_m = pixel_to_world(u, v, H)
#     return np.array([float(x_m), float(y_m), FIXED_DEPTH_Z])


def pixels_to_meters(u, v, H):
    if H is None:
        return None
    world_pt = pixel_to_world(u, v, H)
    if world_pt is None:
        return None
    x_m, y_m = world_pt
    return np.array([float(x_m), float(y_m), FIXED_DEPTH_Z])


class BalloonTrackerNode(Node):
    def __init__(self, image_topic="/image_raw"):
        super().__init__("balloon_tracker")
        # Had to learn the hard way that cv image and ros are not easy to use

        # Direct open webcam, this does not have pop-up window, but that will come from visualize_detector file
        # Select camera 0 is webcam
        # source = "/dev/video0"
        # self.camera = cv2.VideoCapture(source, cv2.CAP_V4L2)
        # # Error if video source cant be opened
        # if not self.camera.isOpened():
        #     self.camera.release()
        #     raise RuntimeError(f"Could not open video source: {source}")

        self.cv_image = None
        self.bridge = CvBridge()
        self.create_subscription(Image, image_topic, self.process_image, 10)

        # for now whacky width and height - UPDATE BASED ON MATTHEW CODE
        self.w = None
        self.h = None
        self.homography_H = None  # From checkerboard calibration

        # Kalman filter state and matrices
        self.x = None
        self.P = np.diag([0.05, 0.05, 0.05, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
        self.H = get_H_3d()
        self.R = get_R_3d(0.015**2, 0.03**2)
        self.last_time = None
        self.last_seen = None
        self.target_position = None
        self.impact_stamp = None

        # Set the striking height, and arm_expected_time which will be based on the /arm_path
        self.y_strike = DEFAULT_Y_STRIKE_M
        self.arm_expected_time = None

        # Publish where the balloon should be for the /arm_path to use
        self.intended_loc_pub = self.create_publisher(
            PointStamped, "/intercept_loc", 10
        )

        # Subscribe to /expected_time from /arm_path to check if the arm will arrive in time for the default height
        self.expected_time_sub = self.create_subscription(
            PointStamped, "/expected_time", self.expected_time_callback, 10
        )

        # Create pop-up window
        cv2.namedWindow("Balloon Tracker Live", cv2.WINDOW_NORMAL)

        self.get_logger().info("balloon node tracker initialized")

        self.create_timer(1.0 / 30.0, self.tracking_loop)

    # From neato soccer code
    def process_image(self, msg):
        """Convert incoming ROS Image message to OpenCV BGR image."""
        self.cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        self.h, self.w, _ = self.cv_image.shape

    # Store timestamp the arm can reach the strike position
    def expected_time_callback(self, msg):
        """Receive arm arrival timestamp from /arm_path via header.stamp."""
        self.arm_expected_time = Time.from_msg(msg.header.stamp)

    def pub_target(self):
        """Published the predicted location and time for striking balloon."""
        # For the ArmNode
        pt_msg = PointStamped()
        pt_msg.header.stamp = self.impact_stamp
        pt_msg.header.frame_id = "base_link"
        pt_msg.point.x = float(self.target_position[0])
        pt_msg.point.y = float(self.target_position[1])
        pt_msg.point.z = float(self.target_position[2])
        self.intended_loc_pub.publish(pt_msg)

        self.get_logger().info("target location published")

    def tracking_loop(self):
        """Loop to read frame, run the filter, and publish intercept."""

        # Maybe wait for this for now...

        # Check image
        if self.cv_image is None:
            return
        frame = self.cv_image
        display = frame.copy()  # Draw on a copy so the original frame stays unchanged.

        # Start clock
        now_ros = self.get_clock().now()
        now_sec = now_ros.nanoseconds * 1e-9
        dt = (now_sec - self.last_time) if self.last_time is not None else (1.0 / 30.0)
        if dt <= 0.0 or dt > 1.0:
            dt = 1.0 / 30.0
        self.last_time = now_sec

        # filter matrices
        F = get_F_3d(dt)
        Q = get_Q_3d(dt, accel_var=2.0)

        # import from detection list and detect balloons
        detection_list = detect_balloons(frame)

        # Draw circles around the balloons in the visualizations
        display = draw_balloons(display, detection_list, H=self.homography_H)

        valid_detections = [
            d for d in detection_list if d[0][2] > 0
        ]  # if colors there which would make it a valid detection, because otherwise it will run through the filter with 0,0,0

        # Require checkerboard calibration to proceed
        if self.homography_H is None:
            corners = detect_checkerboard(frame)
            if corners is not None:
                new_H = calculate_homography(corners)
                if new_H is not None:
                    self.homography_H = new_H
                    self.get_logger().info("Succesful calibration")

            if self.homography_H is None:
                cv2.putText(
                    display,
                    "Not calibrated",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
        else:
            cv2.putText(
                display,
                "Calibrated",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        # if valid detection then take code from the simulation and have it run through filter

        # need to update the below code
        if valid_detections:
            (u, v, _), _ = max(valid_detections, key=lambda d: d[0][2])
            z_meas = pixels_to_meters(u, v, self.homography_H)
            if (
                z_meas is not None
            ):  # Skip if it none, otherwise tries to run through filter
                if self.x is None:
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
                        dtype=np.float64,
                    )
                else:
                    x_pred, P_pred = predict(self.x, self.P, F, Q)
                    self.x, self.P = update(x_pred, P_pred, z_meas, self.H, self.R)
                self.last_seen = now_sec
        elif self.x is not None:
            if (
                now_sec - self.last_seen
            ) > 0.5:  # If the balloon not detected for less than 0.5 second, go with known values from before
                self.x = None
                self.P = np.diag([0.05, 0.05, 0.05, 1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
                self.y_strike = DEFAULT_Y_STRIKE_M
                self.arm_expected_time = None
                return
            else:  # Otherwise, ignore and reset to start again for next balloon. This should happen after balloon popper, or if out of frame
                self.x, self.P = predict(self.x, self.P, F, Q)

        # predict intercept
        if self.x is not None:
            hit_pt, t_rem, _, _ = predict_intercept(
                self.x, y_strike=self.y_strike, current_time=now_sec
            )

            if hit_pt is not None and t_rem is not None:
                impact_ros_time = now_ros + Duration(seconds=float(t_rem))

                # Sanity check: if /arm_path says arm arrives AFTER balloon passes y_strike,
                # lower y_strike so the balloon gives the arm more time to reach the target.
                while (
                    self.arm_expected_time is not None
                    and impact_ros_time < self.arm_expected_time
                    and self.y_strike > MIN_Y_STRIKE_M
                ):
                    self.y_strike = max(MIN_Y_STRIKE_M, self.y_strike - 0.05)
                    self.get_logger().warn(
                        f"Arm too slow for current height; lowering y_strike to {self.y_strike:.2f}m"
                    )
                    hit_pt, t_rem, _, _ = predict_intercept(
                        self.x, y_strike=self.y_strike, current_time=now_sec
                    )
                    if hit_pt is None or t_rem is None:
                        break
                    impact_ros_time = now_ros + Duration(seconds=float(t_rem))

                if hit_pt is not None and t_rem is not None:
                    self.target_position = hit_pt
                    self.impact_stamp = impact_ros_time.to_msg()
                    self.pub_target()

                    # Overlay in the pop-up window
                    cv2.putText(
                        display,
                        f"Target: X={hit_pt[0]:+.2f}m Y={hit_pt[1]:+.2f}m in {t_rem:.2f}s",  # Predicted target
                        (10, self.h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

        cv2.imshow("Balloon Tracker Live", display)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            rclpy.shutdown()

    def destroy_node(self):
        """OpenCV destroyed when node done"""
        cv2.destroyAllWindows()
        super().destroy_node()


def main(args=None):
    """Initializes a node, runs it, and cleans up after termination.
    Input: args(list) -- list of arguments to pass into rclpy. Default None.
    """
    rclpy.init(args=args)  # Initialize communication with ROS
    node = BalloonTrackerNode("/image_raw")  # Create our Node
    try:
        rclpy.spin(node)  # Run the Node until ready to shutdown
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()  # cleanup


if __name__ == "__main__":
    main()
