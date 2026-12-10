import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration

from launch_ros.actions import Node

from ament_index_python.packages import get_package_share_directory


def generate_launch_description():

    # Find package installation directory
    package_path = get_package_share_directory('balloon_ninja')

    # Find URDF
    urdf_path = os.path.join(
        package_path,
        'urdf',
        'gen3_lite.urdf'
    )

    # Read URDF
    with open(urdf_path, 'r') as file:
        robot_description = file.read()

    # Whether to start robot_state_publisher
    publish_description = LaunchConfiguration(
        'publish_robot_description'
    )

    # Robot state publisher
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[
            {'robot_description': robot_description}
        ],
        condition=IfCondition(publish_description)
    )

    # Balloon Ninja arm controller
    arm_node = Node(
        package='balloon_ninja',
        executable='arm',
        name='arm_node',
        output='screen'
    )

    return LaunchDescription([

        DeclareLaunchArgument(
            'publish_robot_description',
            default_value='false',
            description='Whether to launch robot_state_publisher'
        ),

        robot_state_publisher,

        arm_node,

    ])