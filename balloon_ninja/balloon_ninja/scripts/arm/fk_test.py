"""testing arm forwad kinematics"""

" to test run main.py with angles that are the same as the sim"
"to check the sim end effector angles run:"
"ros2 run tf2_ros tf2_echo base_link end_effector_link"

import numpy as np

from urdf_parser import load_robot
from .forward_kinematics import forward_kinematics
from .forward_kinematics import get_position
from .forward_kinematics import get_orientation


# Load the robot model.
robot = load_robot('/home/ellie/ros2_ws/src/Balloon_Ninja/scripts/arm/gen3_lite.urdf'
) #absolute path temporary


# tester joint angles

joint_angles = [
    1.289,
    1.058,
    0.0,
    0.0,
    0.0,
    0.0
]


# Calculate forward kinematics.
T = forward_kinematics(robot, joint_angles)


# Extract position and orientation.
position = get_position(T)
orientation = get_orientation(T)


print("Transformation Matrix:")
print(T)

print("\nEnd Effector Position (meters):")
print(position)

print("\nEnd Effector Orientation:")
print(orientation)