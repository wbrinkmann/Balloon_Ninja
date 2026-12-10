# Balloon_Ninja

build just the balloon_ninja package and then source

        colcon build --packages-select balloon_ninja --symlink-install

launch sim

        ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=yyy.yyy.yyy.yyy use_fake_hardware:=true

run nodes

        ros2 run balloon_ninja node_name

        ros2 run balloon_ninja arm
        ros2 run balloon_ninja arm_path
        ros2 run balloon_ninja balloon_tracker

tester to send coordinates

        ros2 run balloon_ninja robot_frame_testing