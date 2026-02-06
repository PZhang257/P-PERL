#!/usr/bin/env python3
"""
launch_multi_robot_motor_cmd.py
Launch file with motor command residual learning (no Newton-Raphson)
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition

def generate_launch_description():
    
    # Launch arguments
    use_learning_arg = DeclareLaunchArgument(
        'use_learning',
        default_value='true',
        description='Enable motor command residual learning'
    )
    
    algorithm_arg = DeclareLaunchArgument(
        'algorithm',
        default_value='MPC',
        description='Control algorithm (MPC or ACC)'
    )
    
    # Get launch configurations
    use_learning = LaunchConfiguration('use_learning')
    algorithm = LaunchConfiguration('algorithm')
    
    return LaunchDescription([
        # Arguments
        use_learning_arg,
        algorithm_arg,
        
        # System Coordinator
        Node(
            package='multi_robot_controller_v2',
            executable='system_coordinator_node',
            name='system_coordinator',
            output='screen'
        ),
        
        # Robot 1 Interface (Leader) - Port 56789
        Node(
            package='multi_robot_controller_v2',
            executable='robot_interface_node',
            name='robot_1_interface',
            output='screen',
            arguments=['1', '56789', 'FF', 'E']
        ),
        
        # Robot 2 Interface (Follower) - Port 56790
        Node(
            package='multi_robot_controller_v2',
            executable='robot_interface_node',
            name='robot_2_interface',
            output='screen',
            arguments=['2', '56790', 'AA', 'B']
        ),
        
        # Robot 3 Interface (Follower) - Port 56791
        Node(
            package='multi_robot_controller_v2',
            executable='robot_interface_node',
            name='robot_3_interface',
            output='screen',
            arguments=['3', '56792', 'GG', 'H']
        ),
        
        # Data Logger
        Node(
            package='multi_robot_controller_v2',
            executable='data_logger_node',
            name='data_logger',
            output='screen'
        ),
        
        # MPC Algorithm
        Node(
            package='multi_robot_controller_v2',
            executable='mpc_algorithm_node',
            name='mpc_controller',
            output='screen'
        ),
        
        # Motor Command Residual Learning Node (new implementation)
        Node(
            package='multi_robot_controller_v2',
            executable='residual_learning_node_motor_cmd',
            name='residual_learning',
            output='screen',
            condition=IfCondition(use_learning)
        ),
    ])