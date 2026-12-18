# Balloon_Ninja
Computational Robotics Final Project

Using a Kinova gen3 lite to pop a falling balloon.


![Popping Balloon](docs/assets/Final_assets/demo.gif)

Popping a balloon with a tweezer.

<br>

![Poking Balloon](docs/assets/Final_assets/demo_no_pop.gif)

Initial testing, poking a balloon with the pincer of the Kinova robot arm.


Check out our documentation:
https://wbrinkmann.github.io/Balloon_Ninja/ 

## Setup
To setup the Kinova gen3 lite -> [arm_testing/setup.md](arm_testing/setup.md)

Once the kinova is setup, build the balloon_ninja package and source.

        colcon build --packages-select balloon_ninja --symlink-install


## How to Run
1. Either launch the sim (no balloon) or connect to the physical robot.
- launch sim

        ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=yyy.yyy.yyy.yyy use_fake_hardware:=true

- connect to physical robot

        ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=192.168.1.10 

2. start moveit node

        ros2 launch kinova_gen3_lite_moveit_config move_group.launch.py

3. Calibrate arm and camera frame.
- Run move_arm_calibration node

        ros2 run balloon_ninja move_arm_calibration

- Run calibration node

        ros2 run balloon_ninja calibration

4. Wait for calibration to run. make sure the pincer is holding on to the april tag so the camera can see it. 

- Command Line Gripper Control

        # Open gripper
        ros2 action send_goal /gen3_lite_2f_gripper_controller/gripper_cmd \
        control_msgs/action/GripperCommand \
        "{command:{position: 0.0, max_effort: 100.0}}"

        # Close gripper
        ros2 action send_goal /gen3_lite_2f_gripper_controller/gripper_cmd \
        control_msgs/action/GripperCommand \
        "{command:{position: 0.8, max_effort: 100.0}}"                                                            

5. Stop the move_arm_calibration node and run move_arm_tracking node

        ros2 run balloon_ninja move_arm_tracking

6. Run the balloon_tracker_integrated node

        ros2 run balloon_ninja balloon_tracker_integrated
                                                                      