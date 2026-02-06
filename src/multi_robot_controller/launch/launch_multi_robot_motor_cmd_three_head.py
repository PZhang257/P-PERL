#!/usr/bin/env python3
"""
launch_multi_robot_motor_cmd_three_head.py
Launch file using the three-head residual learning node (residual + adaptive integral + dv/du delta).
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition


def generate_launch_description():
    use_learning_arg = DeclareLaunchArgument(
        'use_learning',
        default_value='true',
        description='Enable three-head residual learning'
    )

    return LaunchDescription([
        use_learning_arg,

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

        # Three-head Residual Learning Node
        Node(
            package='multi_robot_controller',
            executable='residual_learning_node_motor_cmd_three_head',
            name='residual_learning_three_head',
            output='screen',
            condition=IfCondition(LaunchConfiguration('use_learning'))
        ),
    ])

