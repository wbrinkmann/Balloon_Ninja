"""Node to calibrate the camera/world frame to the arm frame using AprilTag detection and checkerboard detection."""

import os
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.duration import Duration
from rclpy.node import Node
from std_msgs.msg import Float64MultiArray  # for transformation matrix
from pathlib import Path

# To help for the camera stuff
os.environ["QT_QPA_FONTDIR"] = "/usr/share/fonts/truetype/dejavu"

from balloon_ninja.balloon_tracker_integrated import BalloonTrackerNode
from balloon_ninja.scripts.machine_vision.coordinate_plane import (
    calculate_homography,
    detect_checkerboard,
)
from balloon_ninja.scripts.machine_vision.arm_calibration import (
    calculate_arm_homography,
    detect_apriltag,
    store_tag_position,
)

# Points to send the arm to (x, y, z) in base_link
# x stays fixed so the tag stays in one plane.

depth = 0.35

# z is vertical direction
# y is horizontal direction
ARM_POINTS = [
    (depth, 0.30, 0.55),
    (depth, 0.20, 0.35),
    (depth, 0.10, 0.55),
    # (depth, -0.10, 0.15),
    # (0.30, -0.20, 0.65),
    # (0.30, -0.30, 0.65),
    # (depth, -0.20, 0.45),
    (depth, -0.30, 0.45),
]
MOVE_TIME = 10.0  # seconds to wait for the arm to reach each point
SAVE_PATH = Path(__file__).resolve().parent / "arm_calibration.npz"
# back-up, however likely no longer need this now that publishing


class CalibrationNode(Node):
    """Node to calibrate the camera/world frame to the arm frame
    Publishes the transformation matrix and saves it to a file
    """

    def __init__(self):
        super().__init__("calibration")
        self.point_pub = self.create_publisher(
            PointStamped, "/calibration_loc", 10
        )  # For move_arm_calibration
        self.matrix_pub = self.create_publisher(
            Float64MultiArray, "/transformation_matrix", 10
        )  # for /balloon_tracker
        # Same camera settings as the tracker
        self.device = "/dev/video4"
        self.width, self.height, self.fps = 640, 480, 30.0
        self.exposure = 20
        self.rotate_90 = True
        self.cap = BalloonTrackerNode.open_camera(self)

        self.start_x = 0.35
        self.start_y = 0.00
        self.start_z = 0.40

    def read_frame(self):
        """Get a frame (grab a few first so it isn't an old buffered one)"""
        for _ in range(3):
            self.cap.grab()
        ok, frame = self.cap.read()
        if not ok:
            return None
        if self.rotate_90:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        cv2.imshow("Calibration", frame)
        cv2.waitKey(1)
        return frame

    def wait(self, seconds):
        """Wait while keeping the camera window updating.
        Args:
            seconds: How long to wait in seconds"""
        end = time.time() + seconds
        while time.time() < end:
            self.read_frame()

    def send_point(self, x, y, z):
        """Send a point to the arm_path node to move the arm to.
        Args:
            x: The x coordinate the arm should go to in the arm frame
            y: The y coordinate the arm should go to in the arm frame
            z: The z coordinate the arm should go to in the arm frame"""
        msg = PointStamped()
        msg.header.stamp = (
            self.get_clock().now() + Duration(seconds=MOVE_TIME)
        ).to_msg()
        msg.header.frame_id = "calibration"
        msg.point.x, msg.point.y, msg.point.z = x, y, z
        self.point_pub.publish(msg)
        self.get_logger().info(f"Sent arm to ({x:.2f}, {y:.2f}, {z:.2f})")
        print(f"Sent arm to ({x:.2f}, {y:.2f}, {z:.2f})")

    def run(self):
        """Run the calibration process
        1. Detect checkerboard and calculate homography
        2. Move arm to each point and detect AprilTag to get world coordinates
        3. Calculate arm to world homography
        4. Publish transformation matrix and save to file
        """
        # checkerboard to pixel to world
        H = None
        while H is None:
            frame = self.read_frame()
            if frame is not None:
                corners = detect_checkerboard(frame)
                if corners is not None:
                    H = calculate_homography(corners)
        self.get_logger().info("Checkerboard found")

        # mve arm to each point and record where the tag is
        arm_points = []
        tag_coordinates = []
        for x, y, z in ARM_POINTS:
            self.send_point(x, y, z)
            self.wait(MOVE_TIME)

            tag_corners = None
            for _ in range(30):  # try for about a second
                tag_corners, ids = detect_apriltag(self.read_frame())
                if tag_corners is not None and len(tag_corners) > 0:
                    break
            if tag_corners is None or len(tag_corners) == 0:
                self.get_logger().warn("Tag not seen, skipping this point")
                continue

            store_tag_position(tag_corners, H, tag_coordinates)
            arm_points.append((y, z))  # the two axes in the camera's plane

        # arm to world
        H2 = calculate_arm_homography(arm_points, tag_coordinates)
        print(tag_coordinates)
        np.savez(SAVE_PATH, H=H, H2=H2)
        msg = Float64MultiArray()
        # actually make into message
        msg.data = np.concatenate([H.flatten(), H2.flatten()]).astype(float).tolist()
        self.matrix_pub.publish(msg)
        time.sleep(0.50)  # Brief pause for message before node closes
        self.get_logger().info(
            f"Published /transformation_matrix once and saved H2 to {SAVE_PATH}"
        )
        self.send_point(self.start_x, self.start_y, self.start_z)


def main(args=None):
    rclpy.init(args=args)
    node = CalibrationNode()
    time.sleep(1.0)  # give the publisher time to connect to arm_path
    try:
        node.run()

    except KeyboardInterrupt:
        pass

    finally:
        node.cap.release()
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
