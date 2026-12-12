import cv2
import numpy as np


from .coordinate_plane import *
# ------------------------ APRILTAG LOCALIZATION ITEMS ----------------------------------------------------------
def detect_apriltag(frame):
    """ Detect the corners of an april tag in pixels"""
    # Configure apriltag dictionary and detector
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    parameters = cv2.aruco.DetectorParameters_create()
    # Find corners of apriltag
    corners, ids, rejected = cv2.aruco.detectMarkers(
        frame, aruco_dict, parameters=parameters
    )
    return corners, ids

def apriltag_to_world(corners,H):
    """Convert apriltag corner pixels to world coordinates"""
    if corners is None or len(corners) == 0 or H is None:
        return None
    tag_corners = corners[0].reshape(4, 2)
    # Find center location of tag
    center_x, center_y = tag_corners.mean(axis=0)
    # Pixel to world for x,y
    if H is not None:
        x,y = pixel_to_world(center_x,center_y,H)
    return x,y

def store_tag_position(tag_corners,H,tag_coordinate_list):
    """ Store the position of april tags in list """
    # Make sure tag is detected
    if tag_corners is None or len(tag_corners) == 0 or H is None:
        print("Value not stored")
        return None
    # Add detected tag coordinates to the list
    tag_coordinate_list.append((apriltag_to_world(tag_corners,H)))
    # Print statement verification
    print("Value Stored")
    print(tag_coordinate_list)

    return tag_coordinate_list


