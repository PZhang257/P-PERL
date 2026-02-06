#!/usr/bin/env python3
"""
launch_multi_robot_nn.py
Launch file that includes the NN learning node
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition

def generate_launch_description():
    
    # Launch arguments
    use_nn_arg = DeclareLaunchArgument(
        'use_nn',
        default_value='true',
        description='Enable NN learning node'
    )
    
    algorithm_arg = DeclareLaunchArgument(
        'algorithm',
        default_value='MPC',
        description='Control algorithm (MPC or ACC)'
    )
    
    # Get launch configurations
    use_nn = LaunchConfiguration('use_nn')
    algorithm = LaunchConfiguration('algorithm')
    
    return LaunchDescription([
        # Arguments
        use_nn_arg,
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
        
        # NN Learning Node (conditional on use_nn)
        Node(
            package='multi_robot_controller_v2',
            executable='nn_learning_node',
            name='nn_learning',
            output='screen',
            condition=IfCondition(use_nn)
        ),
    ])
