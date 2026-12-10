# File to create a coordinate plane for detections
# Instrinsic camera calibration is not reFsuired but recommended (the calibration i did last project) 

#!/usr/bin/env python
 
import cv2
import numpy as np
 
# Defining the dimensions of checkerboard
CHECKERBOARD = (6,9) # 10x10 squares
SQUARE_SIZE = 0.1  # in meters (~10cm)

def detect_checkerboard(frame):
    """Find the pixel coordinates of the checkerboard corners"""
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Make sure that chessboard is detected and find corners
    ret, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD)
    # ret is a boolean to make sure chessboard is successfully found
    if not ret:
        return None
        
    return corners

def generate_world_points():
    """Generate the physical coordinates of the checkerboard corners"""
    world_points = []

    # Use checkerboard size and dimensions to create world points
    for y in range(CHECKERBOARD[1]):
        for x in range(CHECKERBOARD[0]):
            world_points.append([
                x * SQUARE_SIZE,
                y * SQUARE_SIZE
            ])
    # Return world points as np array of floats
    return np.array(world_points, dtype=np.float32)

# Conversion matrix
def calculate_homography(corners):
    """Calculate the pixel-to-world transformation matrix"""
    if corners is None:
        return None
    
    # Get pixel and world points
    pixel_points = corners.reshape(-1, 2)
    world_points = generate_world_points()

    # Get homography matrix
    H, mask = cv2.findHomography(pixel_points,world_points)
    if H is None:
        raise RuntimeError("Homography calculation failed")
    print("Homography Matrix:")
    print(H)

    return H

# Pixel to world conversion function
def pixel_to_world(u,v, H):
    """Convert pixel coordinates into world coordinates"""
    if H is None:    
        return None
    # Pixel matrix
    pixel = np.array([[[u, v]]], dtype=np.float32)
    # Use homography matrix to convert pixel to world coord
    world = cv2.perspectiveTransform(pixel, H)
    # World coordinates
    x, y = world[0, 0]
    # Return coordinates as floats
    return float(x),float(y)

# Unused as of 12/6
def world_to_pixel(x, y, H):
    """Convert world coordinates into pixel coordinates"""
    if H is None:
        return None
    # Create inverse matrix of H
    H_inverse = np.linalg.inv(H)
    # World coordinates
    world = np.array([[[x, y]]], dtype=np.float32)
    # Use inverse homography matrix to convert world to pixel coord
    pixel = cv2.perspectiveTransform(world, H_inverse)
    # Pixel coordinates
    u, v = pixel[0, 0]
    # Return coordinates as integers
    return int(round(u)), int(round(v))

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
    tag_corners = corners[0].reshape(4, 2)
    # Find center location of tag
    center_x, center_y = tag_corners.mean(axis=0)
    # Pixel to world for x,y
    if H is not None:
        x,y = pixel_to_world(center_x,center_y,H)
    return x,y

