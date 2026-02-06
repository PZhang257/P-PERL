#!/usr/bin/env python3
"""
RCTB - Robot Control Test Bench Launch File
Modular Multi-Robot System with Plug-and-Play Control Algorithms
"""
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition

def generate_launch_description():
    """Generate modular launch description for RCTB platform"""
    
    # Launch argument to specify which control algorithm to use
    control_algorithm_arg = DeclareLaunchArgument(
        'control_algorithm',
        default_value='acc_algorithm_node',
        description='Control algorithm to use (acc_algorithm_node, pid_algorithm_node, mpc_algorithm_node, etc.)'
    )
    
    # NEW: Launch argument to enable/disable residual learning
    enable_learning_arg = DeclareLaunchArgument(
        'enable_learning',
        default_value='true',
        description='Enable residual learning node (true/false)'
    )
    
    return LaunchDescription([
        control_algorithm_arg,
        enable_learning_arg,
        
        # =============== SYSTEM COORDINATION LAYER ===============
        
        # System Coordinator - manages startup sequence and safety
        Node(
            package='multi_robot_controller_v2',
            executable='system_coordinator_node',
            name='system_coordinator',
            output='screen'
        ),
        
        # =============== ROBOT INTERFACE LAYER ===============
        # These nodes handle all robot communication and data processing
        
        # Robot 1 Interface (Leader - Green robot)
        Node(
            package='multi_robot_controller_v2',
            executable='robot_interface_node',
            name='robot_1_interface',
            arguments=['1', '56789', 'FF', 'E'],  # robot_id, port, prefix, suffix
            output='screen'
        ),
        
        # Robot 2 Interface (Follower - Red robot)
        Node(
            package='multi_robot_controller_v2',
            executable='robot_interface_node',
            name='robot_2_interface',
            arguments=['2', '56790', 'AA', 'B'],  # robot_id, port, prefix, suffix
            output='screen'
        ),
        
        # Robot 3 Interface (Follower)
        Node(
            package='multi_robot_controller_v2',
            executable='robot_interface_node',
            name='robot_3_interface',
            arguments=['3', '56792', 'GG', 'H'],  # robot_id, port, prefix, suffix
            output='screen'
        ),
        
        # =============== CONTROL ALGORITHM LAYER (PLUG-AND-PLAY) ===============
        # Change the executable name to use different algorithms
        
        # Control Algorithm Node
        Node(
            package='multi_robot_controller_v2',
            executable=LaunchConfiguration('control_algorithm'),
            name='control_algorithm',
            output='screen'
        ),
        
        # =============== LEARNING LAYER (CONDITIONAL) ===============
        
        # Residual Learning Node - only launched if enable_learning is true
        Node(
            package='multi_robot_controller_v2',
            executable='residual_learning_node',
            name='residual_learning',
            output='screen',
            condition=IfCondition(LaunchConfiguration('enable_learning'))
        ),
        
        # =============== DATA LOGGING LAYER ===============
        
        # Data Logger - records all experimental data
        Node(
            package='multi_robot_controller_v2',
            executable='data_logger_node',
            name='data_logger',
            output='screen'
        ),
    ])
