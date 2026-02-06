#!/usr/bin/env python3
"""
Launch the full stack with the PPO residual learning node.
Brings up: SystemCoordinator, 3 RobotInterface nodes, DataLogger, MPC, PPO node.
"""
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription([
        # System Coordinator
        Node(
            package='multi_robot_controller',
            executable='system_coordinator_node',
            name='system_coordinator',
            output='screen'
        ),

        # Robot Interfaces
        Node(
            package='multi_robot_controller',
            executable='robot_interface_node',
            name='robot_1_interface',
            output='screen',
            arguments=['1', '56789', 'FF', 'E']
        ),
        Node(
            package='multi_robot_controller',
            executable='robot_interface_node',
            name='robot_2_interface',
            output='screen',
            arguments=['2', '56790', 'AA', 'B']
        ),
        Node(
            package='multi_robot_controller',
            executable='robot_interface_node',
            name='robot_3_interface',
            output='screen',
            arguments=['3', '56792', 'GG', 'H']
        ),

        # Data Logger
        Node(
            package='multi_robot_controller',
            executable='data_logger_node',
            name='data_logger',
            output='screen'
        ),

        # MPC Algorithm
        Node(
            package='multi_robot_controller',
            executable='mpc_algorithm_node',
            name='mpc_controller',
            output='screen'
        ),

        # PPO Residual Learning Node
        Node(
            package='multi_robot_controller',
            executable='residual_learning_node_rl_ppo',
            name='rl_ppo_residual',
            output='screen'
        ),
    ])

