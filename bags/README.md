# bags

## create bag file

for sim:

        ros2 bag record /diagnostics /joint_trajectory_controller/joint_trajectory /new_arm_loc /expected_time /intercept_loc /parameter_events /joint_states -o src/Balloon_Ninja/bags/bag-file-name

for physical arm:

        ros2 bag record /diagnostics /joint_trajectory_controller/joint_trajectory /new_arm_loc /expected_time /intercept_loc /parameter_events /joint_states /fault_controller/internal_fault /fault_controller/transition_event -o src/Balloon_Ninja/bags/bag-file-name

launch moveit node

        ros2 launch kinova_gen3_lite_moveit_config move_group.launch.py

If not downloaded already, download pymoveit2 https://github.com/AndrejOrsula/pymoveit2 

        pip install pymoveit2

Connect to physical arm: 

        ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=192.168.1.10 

        
connect to sim: 

        ros2 launch kortex_bringup gen3_lite.launch.py robot_ip:=yyy.yyy.yyy.yyy use_fake_hardware:=true

## How to Run
To run bag files, connect to the sim and play the bag file you want to run. 

        ros2 bag play <name>

## 1_sim
12/9 - records simulation of points being sent to arm. very jittery but sim works. also starts from zero position

## 2_real
12/9 - records points being sent to arm. ends in joint fault. starting poistion = zero 
 - might be an issue with singularities bc zeros (straight up) is a singularity.
 - there used to be a fault. this bag file does not include a fault. but the arm also does not move. 

 ## 3_real
 ik is failing to find a valid solution?? - chat made arm node to try and solve joint faults. which i thought might be the error. 

## 4_sim
using moveit2 instead of our kinematics and arm scripts. seems to work okay. need to change orientation quaternion so that it doesn't always point up
