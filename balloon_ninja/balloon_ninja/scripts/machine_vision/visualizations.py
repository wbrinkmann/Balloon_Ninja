# File for all live-view visualizations

import cv2
from machine_vision.coordinate_plane import CHECKERBOARD
from machine_vision.coordinate_plane import *
# Drawing balloon detections
def draw_balloons(display, detection_list,H=None):
    """Draw balloon outlines, centers, and detection information."""
    balloon_num = 0
    # For each balloon detected
    for detection in detection_list:
        balloon_num += 1
        # Get center, size, and color of balloon
        ((u, v, radius), color) = detection
        # If actual detection
        if detection != ((0, 0, 0), color):
            # Convert center to integer
            center = (round(u), round(v))
            # Draw a green outline around the balloon
            cv2.circle(display,center,round(radius),(0, 255, 0), 2)
            # Red dot center
            cv2.circle(display, center, 3,(0, 0, 255), -1)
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
                0.5, (0, 255, 0), 2
            )
        else:
            cv2.putText(
                display,
                f"{color} not detected",
                (10, 25 * balloon_num),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (0, 255, 0), 2
            )
    return display

# Draw detected checkerboard
def draw_checkerboard(display, corners):
    """Draw the detected checkerboard corners."""
    if corners is not None:
        cv2.drawChessboardCorners(display, CHECKERBOARD, corners, True)
    return display

def draw_apriltag(display,corners,ids,H):
    """Draw detected apriltag corners"""
    if corners and ids is not None:
        cv2.aruco.drawDetectedMarkers(display, corners, ids)
        if H is not None:
            x, y = apriltag_to_world(corners,H)
            text = f"world: {x:.3f}m, {y:.3f}m, "
            cv2.putText(
                        display,
                        text,
                        (10, 200),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0, 255, 0), 2
        )
    






def draw_text(display,text,pos,color=(0,255,0)):
    # Text format
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    cv2.putText(display,text,pos,cv2.FONT_HERSHEY_SIMPLEX,0.5,color,2)
    if background:
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)