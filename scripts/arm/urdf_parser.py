""" 
loads robot urdf file - contains joint limits and geometries
mostly written with chat
"""

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Optional


# Stores the information about one joint
@dataclass
class Joint:
    name: str
    joint_type: str

    parent: str
    child: str

    # Fixed transformation from parent link to joint frame
    origin_xyz: list
    origin_rpy: list

    # Axis of rotation, expressed in the joint frame
    axis: list

    # Joint limits (radians for revolute joints)
    lower_limit: Optional[float]
    upper_limit: Optional[float]

    velocity_limit: Optional[float]


# Stores all the robot geometry we need for IK
@dataclass
class Robot:
    name: str

    base_link: str
    end_effector_link: str

    # Six arm joints, ordered from base to end effector
    arm_joints: list

    # Fixed joints between the end effector and tool frame
    tool_joints: list


def parse_vector(text, default):
    """
    Convert a string such as '0 0 0.12825' into a list of floats.
    """
    if text is None:
        return default.copy()

    return [float(value) for value in text.split()]


def parse_joint(joint_element):
    """
    Extract information from one URDF joint element.
    """

    name = joint_element.get("name")
    joint_type = joint_element.get("type")

    # Parent and child links
    parent_element = joint_element.find("parent")
    child_element = joint_element.find("child")

    if parent_element is None or child_element is None:
        raise ValueError(f"Joint {name} is missing a parent or child link.")

    parent = parent_element.get("link")
    child = child_element.get("link")

    # Origin: translation and rotation
    origin_element = joint_element.find("origin")

    if origin_element is not None:
        xyz = parse_vector(origin_element.get("xyz"), [0.0, 0.0, 0.0])
        rpy = parse_vector(origin_element.get("rpy"), [0.0, 0.0, 0.0])
    else:
        xyz = [0.0, 0.0, 0.0]
        rpy = [0.0, 0.0, 0.0]

    # Joint axis
    axis_element = joint_element.find("axis")

    if axis_element is not None:
        axis = parse_vector(axis_element.get("xyz"), [0.0, 0.0, 1.0])
    else:
        axis = [0.0, 0.0, 1.0]

    # Joint limits
    limit_element = joint_element.find("limit")

    lower = None
    upper = None
    velocity = None

    if limit_element is not None:
        if limit_element.get("lower") is not None:
            lower = float(limit_element.get("lower"))

        if limit_element.get("upper") is not None:
            upper = float(limit_element.get("upper"))

        if limit_element.get("velocity") is not None:
            velocity = float(limit_element.get("velocity"))

    return Joint(
        name=name,
        joint_type=joint_type,
        parent=parent,
        child=child,
        origin_xyz=xyz,
        origin_rpy=rpy,
        axis=axis,
        lower_limit=lower,
        upper_limit=upper,
        velocity_limit=velocity
    )


def find_joint_chain(joint_map, base_link, target_link):
    """
    Find the sequence of joints connecting base_link to target_link.

    The URDF does not necessarily list joints in kinematic order,
    so we reconstruct the chain using parent and child links.
    """

    chain = []
    current_link = target_link

    while current_link != base_link:

        # Find the joint that connects to the current link
        if current_link not in joint_map:
            raise ValueError(
                f"Could not find a joint connecting to link '{current_link}'."
            )

        joint = joint_map[current_link]

        chain.append(joint)

        # Move one link closer to the base
        current_link = joint.parent

    # We built the chain backwards, so reverse it
    chain.reverse()

    return chain


def load_robot(urdf_path):
    """
    Load a Gen3 Lite URDF and extract the arm and tool geometry.
    """

    # Read the URDF XML file
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    robot_name = root.get("name")

    # Parse every joint in the URDF
    all_joints = {}

    for joint_element in root.findall("joint"):

        joint = parse_joint(joint_element)

        # A child link can only have one parent joint in a URDF tree
        if joint.child in all_joints:
            raise ValueError(
                f"Multiple parent joints found for link '{joint.child}'."
            )

        all_joints[joint.child] = joint

    # Define the arm's starting and ending links
    base_link = "base_link"
    end_effector_link = "end_effector_link"

    # Find the actual six-joint arm chain
    arm_chain = find_joint_chain(
        all_joints,
        base_link,
        end_effector_link
    )

    # Make sure we found the expected six revolute joints
    if len(arm_chain) != 6:
        raise ValueError(
            f"Expected 6 arm joints, but found {len(arm_chain)}."
        )

    for joint in arm_chain:
        if joint.joint_type != "revolute":
            raise ValueError(
                f"Expected a revolute arm joint, but "
                f"'{joint.name}' is {joint.joint_type}."
            )

    # Find the fixed transforms from the end effector to tool_frame
    tool_chain = find_joint_chain(
        all_joints,
        end_effector_link,
        "tool_frame"
    )

    # The tool frame should only contain fixed joints
    for joint in tool_chain:
        if joint.joint_type != "fixed":
            raise ValueError(
                f"Expected a fixed tool joint, but found {joint.name}."
            )

    robot = Robot(
        name=robot_name,
        base_link=base_link,
        end_effector_link=end_effector_link,
        arm_joints=arm_chain,
        tool_joints=tool_chain
    )

    return robot


# Allows this file to be run directly for testing
if __name__ == "__main__":

    robot = load_robot("gen3_lite.urdf")

    print(f"\nRobot: {robot.name}")
    print(f"Base link: {robot.base_link}")
    print(f"End effector: {robot.end_effector_link}")

    print("\nARM JOINTS")

    for joint in robot.arm_joints:
        print(f"\n{joint.name}")
        print(f"  Joint Type: {joint.joint_type}")
        print(f"  Parent: {joint.parent}")
        print(f"  Child: {joint.child}")
        print(f"  Origin XYZ: {joint.origin_xyz}")
        print(f"  Origin RPY: {joint.origin_rpy}")
        print(f"  Axis: {joint.axis}")
        print(f"  Limits: {joint.lower_limit}, {joint.upper_limit}")

    print("\nTOOL JOINTS")

    for joint in robot.tool_joints:
        print(f"\n{joint.name}")
        print(f"  Parent: {joint.parent}")
        print(f"  Child: {joint.child}")
        print(f"  Origin XYZ: {joint.origin_xyz}")
        print(f"  Origin RPY: {joint.origin_rpy}")