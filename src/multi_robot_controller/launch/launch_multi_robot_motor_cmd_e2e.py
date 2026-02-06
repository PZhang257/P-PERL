#!/usr/bin/env python3
"""
launch_multi_robot_motor_cmd_e2e.py
Launch file using the end-to-end motor command node (E2E).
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
        description='Enable E2E learning node'
    )
    test_no_limits_arg = DeclareLaunchArgument(
        'test_no_limits',
        default_value='false',
        description='E2E TEST MODE: after training, NN drives directly (no fallback, no Δu)'
    )

    return LaunchDescription([
        use_learning_arg,
        test_no_limits_arg,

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

        # E2E Residual Learning Node
        Node(
            package='multi_robot_controller',
            executable='residual_learning_node_motor_cmd_e2e',
            name='residual_learning_e2e',
            output='screen',
            parameters=[{
                'e2e_test_no_limits': LaunchConfiguration('test_no_limits')
            }],
            condition=IfCondition(LaunchConfiguration('use_learning'))
        ),
    ])
