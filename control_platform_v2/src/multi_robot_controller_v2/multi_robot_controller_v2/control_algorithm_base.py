#!/usr/bin/env python3
"""
Base Control Algorithm Node - Standard API for all control algorithms
This defines the interface that all control algorithms must implement
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64, Bool, String
from abc import ABC, abstractmethod
import yaml
import os

class ControlAlgorithmBase(Node, ABC):
    """
    Base class for all control algorithms
    Provides standard API and common functionality
    """
    def __init__(self, algorithm_name):
        super().__init__(f'{algorithm_name}_controller')
        
        self.algorithm_name = algorithm_name
        self.active = False
        self.system_ready = False
        
        # Load system configuration
        self.load_system_config()
        
        # Standard ROS 2 interfaces - ALL algorithms use these
        self.setup_standard_interfaces()
        
        # Algorithm-specific initialization
        self.setup_algorithm()
        
        # Subscribe to system control signals
        self.start_sub = self.create_subscription(
            Bool, '/system/start_control', self.start_callback, 10)
        
        self.system_status_sub = self.create_subscription(
            String, '/system/status', self.system_status_callback, 10)
        
        # Control timer - all algorithms run at same frequency
        self.control_timer = self.create_timer(0.1, self.control_loop)
        
        self.get_logger().info(f'{algorithm_name} Control Algorithm initialized - WAITING for start signal')
    
    def load_system_config(self):
        """Load system configuration from YAML file"""
        try:
            config_path = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/config/robot_params.yaml')
            with open(config_path, 'r') as file:
                self.config = yaml.safe_load(file)
            self.get_logger().info('System configuration loaded')
        except Exception as e:
            self.get_logger().warn(f'Could not load config: {e}. Using defaults.')
            self.config = self.get_default_config()
    
    def get_default_config(self):
        """Default configuration if YAML file not found"""
        return {
            'robots': {
                'robot_1': {'role': 'leader'},
                'robot_2': {'role': 'follower', 'follows': 1},
                'robot_3': {'role': 'follower', 'follows': 2}
            },
            'control': {
                'time_interval': 0.1,
                'max_speed': 1.0,
                'min_speed': 0.0
            }
        }
    
    def setup_standard_interfaces(self):
        """
        ═══════════════════════════════════════════════════════════════
        STANDARD ROS INTERFACES - WHERE PROCESSED DATA IS RECEIVED
        ═══════════════════════════════════════════════════════════════
        """
        
        # Command publishers for each robot
        self.robot_cmd_pubs = {}
        for robot_id in [1, 2, 3]:
            self.robot_cmd_pubs[robot_id] = self.create_publisher(
                Twist, f'/robot_{robot_id}/cmd_vel', 10)
        
        # ============ DATA STORAGE FOR PROCESSED ROBOT DATA ============
        self.robot_speeds = {1: 0.0, 2: 0.0, 3: 0.0}      # Current speeds from robots
        self.robot_positions = {1: 0.0, 2: 0.0, 3: 0.0}   # Current positions from robots
        
        # ============ SUBSCRIBE TO PROCESSED DATA FROM ROBOT INTERFACES ============
        for robot_id in [1, 2, 3]:
            # Subscribe to processed speed data
            self.create_subscription(
                Float64, f'/robot_{robot_id}/actual_speed',
                lambda msg, rid=robot_id: self.speed_callback(msg, rid), 10)
            
            # Subscribe to processed position data
            self.create_subscription(
                Float64, f'/robot_{robot_id}/position',
                lambda msg, rid=robot_id: self.position_callback(msg, rid), 10)
        
        # Algorithm status publisher
        self.status_pub = self.create_publisher(String, '/control/status', 10)
    
    def speed_callback(self, msg, robot_id):
        """
        ═══════════════════════════════════════════════════════════════
        RECEIVE PROCESSED SPEED DATA FROM ROBOT INTERFACE
        ═══════════════════════════════════════════════════════════════
        """
        self.robot_speeds[robot_id] = msg.data
        # Example: self.robot_speeds[1] = 0.26 (m/s)
    
    def position_callback(self, msg, robot_id):
        """
        ═══════════════════════════════════════════════════════════════
        RECEIVE PROCESSED POSITION DATA FROM ROBOT INTERFACE  
        ═══════════════════════════════════════════════════════════════
        """
        self.robot_positions[robot_id] = msg.data
        # Example: self.robot_positions[1] = 0.025 (meters)
    
    def start_callback(self, msg):
        """Handle start/stop signals from system coordinator"""
        if msg.data and not self.active:
            self.active = True
            self.get_logger().info(f'🎯 {self.algorithm_name.upper()} ALGORITHM ACTIVATED!')
            self.on_algorithm_start()
        elif not msg.data and self.active:
            self.active = False
            self.stop_all_robots()
            self.get_logger().warn(f'🛑 {self.algorithm_name} algorithm STOPPED')
            self.on_algorithm_stop()
    
    def system_status_callback(self, msg):
        """Handle system status updates"""
        self.system_ready = (msg.data == "running")
    
    def control_loop(self):
        """Main control loop - calls algorithm-specific compute_commands"""
        if not self.active:
            return
        
        try:
            # ============ CALL ALGORITHM-SPECIFIC COMPUTATION ============
            commands = self.compute_commands()
            
            # ============ VALIDATE AND SEND COMMANDS ============
            self.send_commands(commands)
            
            # ============ PUBLISH ALGORITHM STATUS ============
            self.publish_status()
            
        except Exception as e:
            self.get_logger().error(f'Control loop error: {e}')
    
    def send_commands(self, commands):
        """Send velocity commands to robots with safety checks"""
        for robot_id, velocity in commands.items():
            if robot_id in self.robot_cmd_pubs:
                # Safety limits
                velocity = max(min(velocity, self.config['control']['max_speed']), 
                             self.config['control']['min_speed'])
                
                # Create and send command
                cmd_msg = Twist()
                cmd_msg.linear.x = velocity
                cmd_msg.angular.z = 0.0
                
                self.robot_cmd_pubs[robot_id].publish(cmd_msg)
                
                # Log MPC commands periodically for comparison with NN
                if not hasattr(self, '_mpc_log_count'):
                    self._mpc_log_count = {1: 0, 2: 0, 3: 0}
                
                self._mpc_log_count[robot_id] += 1
                if self._mpc_log_count[robot_id] % 50 == 0:  # Log every 50th command
                    self.get_logger().info(f'📊 MPC Robot {robot_id}: Published cmd_vel = {velocity:.3f} m/s (count: {self._mpc_log_count[robot_id]})')
    
    def stop_all_robots(self):
        """Emergency stop for all robots"""
        stop_commands = {1: 0.0, 2: 0.0, 3: 0.0}
        self.send_commands(stop_commands)
    
    def publish_status(self):
        """Publish algorithm status"""
        status_msg = String()
        status_msg.data = f"{self.algorithm_name}_active"
        self.status_pub.publish(status_msg)
    
    # ========== ABSTRACT METHODS - IMPLEMENT IN YOUR ALGORITHM ==========
    
    @abstractmethod
    def setup_algorithm(self):
        """
        Initialize algorithm-specific parameters and data structures
        Called once during node initialization
        """
        pass
    
    @abstractmethod
    def compute_commands(self):
        """
        Compute velocity commands for all robots
        
        This method uses the processed data from:
        - self.robot_speeds[robot_id] (current robot speeds)
        - self.robot_positions[robot_id] (current robot positions)
        
        Returns:
            dict: {robot_id: velocity_command}
                  e.g., {1: 0.5, 2: 0.3, 3: 0.2}
        """
        pass
    
    def on_algorithm_start(self):
        """
        Called when algorithm is activated
        Override for algorithm-specific startup logic
        """
        pass
    
    def on_algorithm_stop(self):
        """
        Called when algorithm is deactivated
        Override for algorithm-specific shutdown logic
        """
        pass
    
    # ========== UTILITY METHODS FOR ALGORITHM IMPLEMENTATIONS ==========
    
    def get_robot_state(self, robot_id):
        """Get current state of a specific robot"""
        return {
            'speed': self.robot_speeds.get(robot_id, 0.0),
            'position': self.robot_positions.get(robot_id, 0.0)
        }
    
    def get_all_robot_states(self):
        """Get current state of all robots"""
        return {rid: self.get_robot_state(rid) for rid in [1, 2, 3]}
    
    def calculate_headway(self, follower_id, leader_id):
        """Calculate headway distance between two robots"""
        leader_pos = self.robot_positions.get(leader_id, 0.0)
        follower_pos = self.robot_positions.get(follower_id, 0.0)
        return leader_pos - follower_pos
    
    def log_debug(self, message):
        """Standardized debug logging"""
        self.get_logger().debug(f'[{self.algorithm_name}] {message}')
    
    def log_info(self, message):
        """Standardized info logging"""
        self.get_logger().info(f'[{self.algorithm_name}] {message}')
