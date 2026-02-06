#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ROS setup scripts reference unset vars; `set -u` breaks sourcing them.
set +u
source /opt/ros/humble/setup.bash
set -u

cd "$ROOT_DIR/src"
colcon build --packages-select multi_robot_controller

set +u
source "$ROOT_DIR/src/install/setup.bash"
set -u

ros2 launch multi_robot_controller launch_multi_robot_terminal_control.py
