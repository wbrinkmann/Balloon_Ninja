
#!/usr/bin/env python
"""Calibrate a checkerboard plane and convert between pixels and world coordinates.
World coordinates are expressed in meters using the configured checkerboard
square size.
"""
import cv2
import numpy as np
 
# Defining the dimensions of checkerboard
CHECKERBOARD = (9,9) # 10x10 squares
SQUARE_SIZE = 0.1  # in meters (~10cm)

def detect_checkerboard(frame):
    """Find the pixel coordinates of the checkerboard corners
    Args:
        frame: The frame given by the camera
    Returns:
        corners: The corners of the detected checkerboard frame
        or None
    """
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Make sure that chessboard is detected and find corners
    ret, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD)
    # ret is a boolean to make sure chessboard is successfully found
    if not ret:
        return None
        
    return corners

def generate_world_points():
    """Generate the physical coordinates of the checkerboard corners
    Returns:
        Numpy array of world points based on checkerboard dimensions
    """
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
    """Calculate the pixel-to-world transformation matrix
    Args:
        corners: The corners of the detected checkerboard
    Returns:
        The homography matrix H to transform any point on the pixel coordinate
        plane to world coordinate plane.
        or None
    """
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
    """Convert pixel coordinates into world coordinates
    Args:
        u: The pixel coordinate in the x axis
        v: The pixel coordinate in the y axis
        H: The homography matrix for pixel-to-world conversions
    Returns: 
        X, Y world coordinates 
        or None
    """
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


def world_to_pixel(x, y, H):
    """Convert world coordinates into pixel coordinates
    Args:
        x: The world coordinate in the x axis
        y: The world coordinate in the y axis
        H: The homography matrix for pixel-to-world conversions
    Returns: 
        u, v pixel coordinates 
        or None
    """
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



