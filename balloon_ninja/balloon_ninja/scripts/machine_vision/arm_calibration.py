"""Locate AprilTags and calibrate transformations between arm and world coordinates."""
import cv2
import numpy as np
from .coordinate_plane import *
# ------------------------ APRILTAG LOCALIZATION ITEMS ----------------------------------------------------------
def detect_apriltag(frame):
    """ Detect the corners of an april tag in pixels
    Args:
        frame: The frame from the camera
    Returns: 
        Array for corners and array for ids of april tags
    """
    if frame is None or frame.size == 0:
        return None, None

    # Configure apriltag dictionary and detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)

    # check which version of OpenCV because the functionality is different
    if hasattr(cv2.aruco, "ArucoDetector"):
        # Modern API, including OpenCV 5.0
        parameters = cv2.aruco.DetectorParameters()
        detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

        # Find corners of apriltag
        corners, ids, rejected = detector.detectMarkers(frame)

    else:
        # Older API, including OpenCV 4.6
        parameters = cv2.aruco.DetectorParameters_create()

        # Find corners of apriltag
        corners, ids, rejected = cv2.aruco.detectMarkers(
            frame, aruco_dict, parameters=parameters,
        )

    return corners, ids

# To get H for pixel to world, refer to coordinate_plane.py's calculate_homography function
# Basically you need the pixel to world calibration from checkerboard for this
def apriltag_to_world(corners,H):
    """Convert apriltag corner pixels to world coordinates
    Args:
        corners: The corners of a detected apriltag as array
        H: The pixel to world homography matrix
    Returns:
        X,Y World coordinates of the center of april tag
    """
    if corners is None or len(corners) == 0 or H is None:
        return None
    tag_corners = corners[0].reshape(4, 2)
    # Find center location of tag
    center_x, center_y = tag_corners.mean(axis=0)
    # Pixel to world for x,y
    if H is not None:
        world_x,world_y = pixel_to_world(center_x,center_y,H)
    return world_x, world_y

def store_tag_position(tag_corners,H,tag_coordinate_list):
    """ Store the position of april tags in list 
    Args:
        tag_corners: Corners of detected apriltag as array
        H: The pixel to world homography matrix
        tag_coordinate_list: List of april tag coordinate
    Returns:
        List of april tag coordinate pairs with new coordinate appended
    """
    # Make sure tag is detected
    if tag_corners is None or len(tag_corners) == 0 or H is None:
        print("Value not stored")
        return tag_coordinate_list
    # Add detected tag coordinates to the list
    tag_coordinate_list.append((apriltag_to_world(tag_corners,H)))
    # Print statement verification
    print("Tag coordinate stored")
    print(tag_coordinate_list)

    return tag_coordinate_list

# Arm points to world Conversion matrix
def calculate_arm_homography(arm_points,tag_coordinates):
    """Get the conversion matrix of arm points to world coordinates
    Args:
        arm_points: List of x,y pair arm points
        tag_coordinates: List of world_x, world_y pair tag coordinates
    Returns:
        The conversion matrix of arm points to world coordinates
    """
    if arm_points is None or tag_coordinates is None:
        return None
    # Error if unequal lengths
    if len(arm_points) != len(tag_coordinates):
        print(
            f"Arm points length = {len(arm_points)}.\n"
            f"Tag coordinates length = {len(tag_coordinates)}."
        )
        raise RuntimeError("Unequal List Lengths")

    # Convert lists to numpy arrays and reshape
    arm_points = np.asarray(arm_points, dtype=np.float64).reshape(-1, 2)
    tag_coordinates = np.asarray(tag_coordinates, dtype=np.float64).reshape(-1, 2)

    # Get homography matrix
    H2, mask = cv2.findHomography(arm_points,tag_coordinates)
    if H2 is None:
        raise RuntimeError("Arm Homography calculation failed")
    print("Homography Matrix:")
    print(H2)

    return H2

def arm_to_world(arm_x,arm_y, H2):
    """Convert arm points into world coordinates
    Args:
        arm_x: The arm's x coordinate in the arm frame
        arm_y: The arm's y coordinate in the arm frame
        H2: The arm point to world point conversion matrix
    Returns:
        The world coordinate x,y pair of the arm point
    """
    if H2 is None:    
        return None
    # Arm point matrix
    point = np.array([[[arm_x, arm_y]]], dtype=np.float64)
    # Use homography matrix to convert arm point to world coord
    world = cv2.perspectiveTransform(point, H2)
    # World coordinates
    world_x, world_y = world[0, 0]
    # Return coordinates as floats
    return float(world_x),float(world_y)

def world_to_arm(world_x, world_y, H2):
    """Convert world coordinates into arm coordinates
    Args:
        world_x: The x coordinate the arm should go to in the world frame
        world_y: The y coordinate the arm should go to in the world frame
        H2: The arm point to world coordinate conversion matrix
    Returns:
        The arm frame x,y coordinates to write to the robot arms
    """
    if H2 is None:
        return None
    # Create inverse matrix of H
    H2_inverse = np.linalg.inv(H2)
    # World coordinates
    world = np.array([[[world_x, world_y]]], dtype=np.float64)
    # Use inverse homography matrix to convert world to arm coord
    arm = cv2.perspectiveTransform(world, H2_inverse)
    # Arm coordinates
    arm_x, arm_y = arm[0, 0]
    # Return arm points as floats not rounded
    return float(arm_x), float(arm_y)