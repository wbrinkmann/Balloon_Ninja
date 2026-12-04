"""writes forward kinematics for kinova gen3_lite robot arm 
based on standard Denavit-Hartenburg (DH) Parameters."""

import numpy as np
# from urdf_parser import load_robot
        # should be done in main

def rotation_from_rpy(rpy):
    """takes roll pitch and yaw values from joint and 
    turns it into a rotation matrix
      """

    roll, pitch, yaw = rpy

    rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])

    ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0,1,0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])

    rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])

    # multiply roll pitch and yaw to get final rotation matrix
    # does not account for gimbal lock
    rtotal = rx @ ry @ rz

    return rtotal

def rotation_from_axis_angle(axis, angle):
    """takes the given joint angle and applies it to any arbitraty axis of rotation 
    (in this case the axis of rotation for the joint the angle is being applied to)
    using Rodrigues' rotation formula
    
    axis: list [x y z] that shows which axis the joint moves around (the same for all kinova joints)
    angle: the angle (radians) that the joint is supposed to be at
    """
    axis = np.array(axis, dtype=float)
    axis = axis/np.linalg.norm(axis) # normalize to unit vector

    x,y,z = axis

    K = np.array([
        [0, -z, y],
        [z, 0, -x],
        [-y, x, 0]
    ])

    I = np.eye(3) # create identity matrix

    R = I + np.sin(angle) * K + (1 - np.cos(angle))* (K @ K) # rrodrigues' rotation formula

    return R

def origin_transform(joint):
    """ get fixed transformation matrix from a joint's URDF origin. 
    Combine the joint's XYZ translation and RPY rotation"""
    T = np.eye(4)

    # create transformation matrix (rotation matrix in top left 3x3 and position in right col (3x1))
    T[:3,:3] = rotation_from_rpy(joint.origin_rpy)
    T[:3, 3] = joint.origin_xyz

    return T

def joint_motion_transform(joint, angle):
    """get transformation matrix from given angle movement"""
    T = np.eye(4)

    T[:3, :3] = rotation_from_axis_angle(joint.axis, angle)

    return T

# returns final transformation given the joint angles
def forward_kinematics(robot, joint_angles):
    """returns the x,y,z position of the end effector
    joint_angles: matrix of the six joint angles
    robot: robot object with joint limiations and geometries
    """
    # joint_angles = np.asarray(joint_angles, dtype=float).flatten() # accodring to chat idk

    # start at base coordinates
    T = np.eye(4)

    for joint, angle in zip(robot.arm_joints, joint_angles):
        # fixed transformation from URDF
        T_origin = origin_transform(joint)

        # transformation from angle movement
        T_motion = joint_motion_transform(joint, angle)

        # multiply base coordinates
        T = T @ T_origin @ T_motion

    return T


# helper functions
def get_position(T):
    """return [x y z] position of end effector"""

    return T[:3, 3]

def get_orientation(T):
    """return orientation of end effector (3x3 rotation matrix)"""
    return T[:3, :3]



