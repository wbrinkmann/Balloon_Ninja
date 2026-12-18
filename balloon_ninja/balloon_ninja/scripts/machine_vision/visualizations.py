"""Draw balloon detections, checkerboard corners, and AprilTags on camera frames."""
import cv2
from .coordinate_plane import CHECKERBOARD
from .coordinate_plane import *
from .arm_calibration import *

# Drawing balloon detections
def draw_balloons(display, detection_list, H=None):
    """Draw balloon outlines, centers, and detection information.
    Args:
        display: The frame to draw balloon detections on
        detection_list: List of detected balloons with center, radius, and color
        H: The homography matrix for pixel-to-world conversions
    Returns:
        display: The frame with balloon detections and information drawn
    """
    balloon_num = 0
    # For each balloon detected
    for detection in detection_list:
        balloon_num += 1
        # Get center, size, and color of balloon
        (u, v, radius), color = detection
        # If actual detection
        if detection != ((0, 0, 0), color):
            # Convert center to integer
            center = (round(u), round(v))
            # Draw a green outline around the balloon
            cv2.circle(display, center, round(radius), (0, 255, 0), 2)
            # Red dot center
            cv2.circle(display, center, 3, (0, 0, 255), -1)
            # Display status of each balloon in top left
            if H is not None:
                x, y = pixel_to_world(u, v, H)

                text = (
                    f"{color} pixel: {center}, "
                    f"world: {x:.3f}m, {y:.3f}m, "
                    f"radius: {round(radius)}"
                )

            else:
                text = f"{color} center: {center}, radius: {round(radius)}"
            cv2.putText(
                display,
                text,
                (10, 25 * balloon_num),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
        else:
            cv2.putText(
                display,
                f"{color} not detected",
                (10, 25 * balloon_num),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )
    return display


# Draw detected checkerboard
def draw_checkerboard(display, corners):
    """Draw the detected checkerboard corners.
    Args:
        display: The frame to draw checkerboard corners on
        corners: The detected pixel coordinates of the checkerboard corners
    Returns:
        display: The frame with checkerboard corners drawn
    """
    if corners is not None:
        cv2.drawChessboardCorners(display, CHECKERBOARD, corners, True)
    return display

# Draw detected apriltag
def draw_apriltag(display, corners, ids, H):
    """Draw detected AprilTag corners and world coordinates.
    Args:
        display: The frame to draw AprilTag detections on
        corners: The detected pixel coordinates of the AprilTag corners
        ids: The IDs of the detected AprilTags
        H: The homography matrix for pixel-to-world conversions
    Returns:
        display: The frame with AprilTag detections and world coordinates drawn
    """
    if corners and ids is not None:
        cv2.aruco.drawDetectedMarkers(display, corners, ids)
        if H is not None:
            x, y = apriltag_to_world(corners, H)
            text = f"world: {x:.3f}m, {y:.3f}m, "
            cv2.putText(
                display, text, (10, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )
    return display
