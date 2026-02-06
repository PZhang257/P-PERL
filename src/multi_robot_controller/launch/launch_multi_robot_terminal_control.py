#!/usr/bin/env python3
"""
launch_multi_robot_terminal_control.py

Minimal stack for manual terminal control (no MPC / no learning):
  - SystemCoordinator (manual start)
  - RobotInterface nodes (x3)
  - DataLogger

Use a second terminal to run:
  python3 ~/PERL/src/multi_robot_controller/multi_robot_controller/terminal_speed_command_node.py
"""

from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            Node(
                package="multi_robot_controller",
                executable="system_coordinator_node",
                name="system_coordinator",
                output="screen",
            ),
            Node(
                package="multi_robot_controller",
                executable="robot_interface_node",
                name="robot_1_interface",
                output="screen",
                arguments=["1", "56789", "FF", "E"],
            ),
            Node(
                package="multi_robot_controller",
                executable="robot_interface_node",
                name="robot_2_interface",
                output="screen",
                arguments=["2", "56790", "AA", "B"],
            ),
            Node(
                package="multi_robot_controller",
                executable="robot_interface_node",
                name="robot_3_interface",
                output="screen",
                arguments=["3", "56792", "GG", "H"],
            ),
            Node(
                package="multi_robot_controller",
                executable="data_logger_node",
                name="data_logger",
                output="screen",
            ),
        ]
    )

