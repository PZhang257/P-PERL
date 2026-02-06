#!/usr/bin/env python3
"""
launch_multi_robot_mpc_only.py
MPC-only launch: no residual learning; robot interfaces map /cmd_vel directly.
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # System Coordinator (manual start mode)
        Node(
            package='multi_robot_controller',
            executable='system_coordinator_node',
            name='system_coordinator',
            output='screen',
        ),

        # Robot 1 Interface (Leader) - Port 56789
        Node(
            package='multi_robot_controller',
            executable='robot_interface_node_mpc_only',
            name='robot_1_interface',
            output='screen',
            arguments=['1', '56789', 'FF', 'E'],
        ),

        # Robot 2 Interface (Follower) - Port 56790
        Node(
            package='multi_robot_controller',
            executable='robot_interface_node_mpc_only',
            name='robot_2_interface',
            output='screen',
            arguments=['2', '56790', 'AA', 'B'],
        ),

        # Robot 3 Interface (Follower) - Port 56792
        Node(
            package='multi_robot_controller',
            executable='robot_interface_node_mpc_only',
            name='robot_3_interface',
            output='screen',
            arguments=['3', '56792', 'GG', 'H'],
        ),

        # Data Logger
        Node(
            package='multi_robot_controller',
            executable='data_logger_node',
            name='data_logger',
            output='screen',
        ),

        # MPC Algorithm
        Node(
            package='multi_robot_controller',
            executable='mpc_algorithm_node',
            name='mpc_controller',
            output='screen',
        ),
    ])

