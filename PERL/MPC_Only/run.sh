#!/bin/bash
set -euo pipefail

# Source the correct installation
source "$HOME/PERL/src/install/setup.bash"

# Launch MPC-only platform (no residual learning)
ros2 launch multi_robot_controller launch_multi_robot_mpc_only.py

