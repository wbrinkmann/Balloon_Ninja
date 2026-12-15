import numpy as np
from scipy.spatial.transform import Rotation
from .forward_kinematics import forward_kinematics
from .jacobian import calculate_jacobian

def inverse_kinematics(robot, target_position, target_rotation, initial_angles, max_iterations=1000, position_tolerance=0.001,
                       orientation_tolerance=0.01, damping = 0.5, learning_rate=0.5, orientation_weight=0.1):
    """Calculate the inverse kinematics for the robot arm to reach the target position and orientation.
        Args:
        robot: The robot arm object with joint limitations and geometries
        target_position: The desired end-effector position as a 3D vector [x, y, z]
        target_rotation: The desired end-effector orientation as a 3x3 rotation matrix
        initial_angles: The initial joint angles as a list or array
        max_iterations: Maximum number of iterations for convergence
        position_tolerance: Tolerance for position error (in meters)
        orientation_tolerance: Tolerance for orientation error (in radians)
        damping: Damping factor for the damped least squares method
        learning_rate: Learning rate for updating joint angles
        orientation_weight: Weighting factor for orientation error in the Jacobian

        Returns:
        The calculated joint angles as a numpy array and a boolean indicating success or failure
        """

    #initial joint angles
    q = np.array(initial_angles, dtype=float).flatten()
    print(q)
    target_position = np.array(target_position, dtype=float)
    target_rotation = np.array(target_rotation, dtype=float)

    #joint limits from urdf
    lower_limits = np.array([-2.69, -2.69, -2.69, -2.59, -2.57, -2.59])
    upper_limits = np.array([ 2.69,  2.36,  2.69,  2.59,  2.57,  2.59])

    # Apply radian safety buffer
    lower_limits += 0.3
    upper_limits -= 0.3

    q = np.clip(q, lower_limits, upper_limits) #make sure initial angles are within limits

    for iteration in range(max_iterations):
        #find current end-effector position
        
        T = forward_kinematics(robot, q)
        current_position = T[:3, 3]
        current_rotation = T[:3, :3]

        #position error
        position_error = target_position - current_position

        #orientation error
        R_error = target_rotation @ current_rotation.T
        orientation_error = Rotation.from_matrix(R_error).as_rotvec()

        #check covergence
        position_error_norm = np.linalg.norm(position_error)
        orientation_error_norm = np.linalg.norm(orientation_error)

        if (
            position_error_norm < position_tolerance and orientation_error_norm < orientation_tolerance
        ):
            print("target reached")
            print("iterations:", iteration)
            print("joint angles:", q)
            return q, True

        #calculate jacobian
        J = calculate_jacobian(robot, q)

        #weight orientation
        J_weighted = J.copy()

        #check for singularity
        singular_values = np.linalg.svd(J_weighted, compute_uv=False)
        min_singular_value = np.min(singular_values)

        print("Smallest singular value:", min_singular_value)
        
        singularity_threshold = 0.01 #can change later

        if min_singular_value < singularity_threshold:
            print("Warning: Robot is approaching a singularity!")
            return q, False

        J_weighted[3:, :] *= orientation_weight

        error = np.concatenate([position_error, orientation_weight * orientation_error])

        #damped least squares
        I = np.eye(6)
        dq = J_weighted.T @ np.linalg.solve(J_weighted @ J_weighted.T + damping**2 * I, error)

        #limit joint movement
        max_step = 0.15

        dq_norm = np.linalg.norm(dq)

        if dq_norm > max_step:
            dq *= max_step / dq_norm

        #update joint angles
        q += learning_rate * dq

        #enforce joint limits
        q = np.clip(q, lower_limits, upper_limits)

    return q, False