#!/usr/bin/env python3
"""
launch_multi_robot_pure_nn.py
Launch file for Pure NN learning (without physical model)
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    
    # Launch arguments
    algorithm_arg = DeclareLaunchArgument(
        'algorithm',
        default_value='MPC',
        description='Control algorithm (MPC or ACC)'
    )
    
    # Get launch configurations
    algorithm = LaunchConfiguration('algorithm')
    
    return LaunchDescription([
        # Arguments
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
        
        # Robot 3 Interface (Follower) - Port 56792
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
        
        # Pure NN Learning Node
        Node(
            package='multi_robot_controller_v2',
            executable='pure_nn_learning_node',
            name='pure_nn_learning',
            output='screen'
        ),
    ])