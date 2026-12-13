# Balloon_Ninja

https://wbrinkmann.github.io/Balloon_Ninja/     

build just the balloon_ninja package and then source

        colcon build --packages-select balloon_ninja --symlink-install

launch sim

        ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=yyy.yyy.yyy.yyy use_fake_hardware:=true

connect to physical robot

```ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=192.168.1.10 ```

start moveit node

```ros2 launch kinova_gen3_lite_moveit_config move_group.launch.py```

run nodes

        ros2 run balloon_ninja node_name

        ros2 run balloon_ninja move_arm
        ros2 run balloon_ninja calibration
        ros2 run balloon_ninja balloon_tracker_integrated

tester to send coordinates

        ros2 run balloon_ninja robot_frame_testing

Command Line Gripper Control

        # Open gripper
        ros2 action send_goal /gen3_lite_2f_gripper_controller/gripper_cmd \
        control_msgs/action/GripperCommand \
        "{command:{position: 0.0, max_effort: 100.0}}"

        # Close gripper
        ros2 action send_goal /gen3_lite_2f_gripper_controller/gripper_cmd \
        control_msgs/action/GripperCommand \
        "{command:{position: 0.8, max_effort: 100.0}}"                                                                      