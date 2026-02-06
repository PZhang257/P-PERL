#!/bin/bash
# Source the correct installation
source /home/cats/PERL/src/install/setup.bash

# Launch with motor command residual learning
ros2 launch multi_robot_controller launch_multi_robot_motor_cmd.py
