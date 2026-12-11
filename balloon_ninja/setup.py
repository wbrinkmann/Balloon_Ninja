from setuptools import find_packages, setup
from glob import glob
import os

package_name = "balloon_ninja"

setup(
    name=package_name,
    version="0.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        # Register package with ROS2
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        # Install package.xml
        ("share/" + package_name, ["package.xml"]),
        # Install URDF files
        (os.path.join("share", package_name, "urdf"), glob("urdf/*")),
        # Install launch files
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ellie",
    maintainer_email="elliek803@yahoo.com",
    description="Balloon Ninja Kinova Gen3 Lite robot control package",
    license="TODO",
    extras_require={
        "test": ["pytest"],
    },
    entry_points={
<<<<<<< HEAD
        "console_scripts": [
            "arm = balloon_ninja.arm:main",
            "robot_frame_testing = balloon_ninja.robot_frame_testing:main",
            "arm_path = balloon_ninja.arm_path:main",
            "balloon_tracker = balloon_ninja.balloon_tracker:main",
            "balloon_tracker_integrated = balloon_ninja.balloon_tracker_integrated:main",
            "camera = balloon_ninja.camera:main",
=======
        'console_scripts': [
            'arm = balloon_ninja.arm:main',
            'robot_frame_testing = balloon_ninja.robot_frame_testing:main',
            'arm_path = balloon_ninja.arm_path:main',
            'balloon_tracker = balloon_ninja.balloon_tracker:main',
            'move_arm = balloon_ninja.move_arm:main',
>>>>>>> refs/remotes/origin/main
        ],
    },
)
