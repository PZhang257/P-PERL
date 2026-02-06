#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

set +u
source /opt/ros/humble/setup.bash
source "$ROOT_DIR/src/install/setup.bash"
set -u

python3 -u "$ROOT_DIR/src/multi_robot_controller/multi_robot_controller/terminal_speed_command_node.py"
