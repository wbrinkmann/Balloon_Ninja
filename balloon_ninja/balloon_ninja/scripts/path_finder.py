"""path finding algorithm -- currently just cartesian waypoints in a path"""

import numpy as np

def find_path(initial_location, final_location, dist_btw):
    """i
    intial location: x,y,z points 
    final location: x, y,z points
    dist_btw: distance needed betweeen each waypoint
    
    returns: matrix with path, a list of xyz points the arm should follow"""

    # set to numpy array
    initial_location = np.array(initial_location)
    final_location = np.array(final_location)

    # find path distance to see how many waypoints are needed
    dist = np.linalg.norm(final_location-initial_location)
    num_waypoints = max(2, int(np.ceil(dist / dist_btw)) + 1)
    path = np.linspace(initial_location, final_location, num_waypoints)

    return path
    
