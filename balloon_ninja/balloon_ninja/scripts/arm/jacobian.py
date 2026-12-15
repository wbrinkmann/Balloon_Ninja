import numpy as np
from .forward_kinematics import forward_kinematics, origin_transform, joint_motion_transform

def calculate_jacobian(robot, joint_angles):
    """calculate the jacobian matrix for the robot arm with the joint angles

    Args:
        robot: robot arm with joint limiations and geometries
        joint_angles: matrix of the six joint angles
    Returns:
        The jacobian matrix as a numpy array   
    """

    T = np.eye(4)

    joint_positions = []
    joint_axes = []

    for joint, angle in zip(robot.arm_joints, joint_angles):
        T = T @ origin_transform(joint)
        axis = T[:3, :3] @ np.array(joint.axis)

        joint_positions.append(T[:3, 3].copy())
        joint_axes.append(axis.copy())

        T = T @ joint_motion_transform(joint, angle)

    end_position = T[:3, 3]

    J = np.zeros((6, len(joint_angles)))

    for i in range(len(joint_angles)):
        z = joint_axes[i]
        p = joint_positions[i]

        J[:3, i] = np.cross(z, end_position - p)
        J[3:, i] = z

        # print("Number of robot joints:", len(robot.arm_joints))
        # print("Number of joint angles:", len(joint_angles))
        # print("Number of joint axes:", len(joint_axes)) 
        # print("Robot joints:", [joint.name for joint in robot.arm_joints])

    return J