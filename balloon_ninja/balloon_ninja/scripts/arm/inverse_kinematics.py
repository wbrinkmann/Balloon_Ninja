import numpy as np
from scipy.spatial.transform import Rotation
from .forward_kinematics import forward_kinematics
from .jacobian import calculate_jacobian

def inverse_kinematics(robot, target_position, target_rotation, initial_angles, max_iterations=1000, position_tolerance=0.001,
                       orientation_tolerance=0.01, damping = 0.5, learning_rate=0.5, orientation_weight=0.1):
    """Calculate the inverse kinematics for the robot arm to reach the target position and orientation."""

    #initial joint angles
    q = np.array(initial_angles, dtype=float).flatten()
    print(q)
    target_position = np.array(target_position, dtype=float)
    target_rotation = np.array(target_rotation, dtype=float)

    #joint limits
    joint_limits = np.array([2.69, 2.69, 2.69, 2.59, 2.57, 2.59]) #limits from joy_teleop.py

    lower_limits = -joint_limits + 0.1
    upper_limits = joint_limits - 0.1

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