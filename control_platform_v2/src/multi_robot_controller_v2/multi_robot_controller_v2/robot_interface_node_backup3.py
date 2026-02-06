#!/usr/bin/env python3
"""
Robot Interface Node - Handles socket communication with individual robots
Data Reception and Processing happens here
Modified to include:
- Initial position offsets for encoder-based tracking
- Proper RPM mapping from CSV file
- Correct command generation
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float64
from geometry_msgs.msg import Twist
import socket
import threading
import re
import numpy as np
import pandas as pd
import time
import yaml
import os

class RobotInterfaceNode(Node):
    def __init__(self, robot_id, port, command_prefix, command_suffix):
        super().__init__(f'robot_{robot_id}_interface')
        
        self.robot_id = robot_id
        self.port = port
        self.command_prefix = command_prefix
        self.command_suffix = command_suffix
        self.host = '192.168.1.103'  # Update this to match your robot network
        
        # Load configuration to get initial position
        self.load_config()
        
        # Load RPM mapping for this robot
        self.load_rpm_mapping()
        
        # Socket setup
        self.socket = None
        self.client_socket = None
        self.running = True
        self.robot_connected = False
        
        # ROS 2 Publishers - send data to other nodes
        self.speed_pub = self.create_publisher(
            Float64, f'/robot_{robot_id}/actual_speed', 10)
        self.position_pub = self.create_publisher(
            Float64, f'/robot_{robot_id}/position', 10)
        self.raw_data_pub = self.create_publisher(
            String, f'/robot_{robot_id}/raw_data', 10)
        self.connection_pub = self.create_publisher(
            String, f'/robot_{robot_id}/connection_status', 10)
        
        # ROS 2 Subscribers - receive commands from control algorithms
        self.cmd_sub = self.create_subscription(
            Twist, f'/robot_{robot_id}/cmd_vel', 
            self.cmd_callback, 10)
        
        # Robot state variables with initial position offset
        self.current_speed = 0.0
        
        # CRITICAL: Set initial position based on robot's physical starting location
        self.initial_position = self.get_initial_position()
        self.current_position = self.initial_position
        self.encoder_distance = 0.0  # Distance from encoder (starts at 0)
        self.distance_traveled = []
        
        # Command tracking
        self._cmd_count = 0
        
        # Start socket server
        self.setup_socket()
        
        # Command to send to robot
        self.current_command = f"{self.command_prefix}000000{self.command_suffix}"
        
        # Timer to publish connection status
        self.status_timer = self.create_timer(1.0, self.publish_connection_status)
        
        self.get_logger().info(f'Robot {robot_id} interface initialized on port {port}')
        self.get_logger().info(f'Initial position: {self.initial_position:.2f}m')
        self.get_logger().info(f'RPM mapping loaded: {len(self.rpm_mapping)} entries')
    
    def load_config(self):
        """Load system configuration from YAML file"""
        try:
            config_path = os.path.expanduser('~/RCTB/src/multi_robot_controller/config/robot_params.yaml')
            with open(config_path, 'r') as file:
                self.config = yaml.safe_load(file)
        except Exception as e:
            self.get_logger().warn(f'Could not load config: {e}. Using defaults.')
            self.config = None
    
    def get_initial_position(self):
        """Get initial position for this robot from config or use defaults"""
        default_positions = {
            1: 0.0,      # Leader starts at 0
            2: -0.95,    # 0.95m behind robot 1
            3: -1.90     # 0.95m behind robot 2 (1.90m behind robot 1)
        }
        
        if self.config:
            try:
                robot_key = f'robot_{self.robot_id}'
                return self.config['robots'][robot_key].get('initial_position', 
                                                           default_positions[self.robot_id])
            except:
                pass
        
        return default_positions.get(self.robot_id, 0.0)
    
    def load_rpm_mapping(self):
        """Load RPM to speed mapping from CSV file"""
        try:
            # Try to load the RPM mapping file
            rpm_file = os.path.expanduser('~/RCTB/src/multi_robot_controller/data/interpolated_rpm_robot_7_95.csv')
            
            if os.path.exists(rpm_file):
                real_speed = pd.read_csv(rpm_file)
                real_speed['Y'] = real_speed['Y'].round(decimals=3)  # Speed
                real_speed['X'] = real_speed['X'].round(decimals=0)  # RPM
                
                # Create speed-to-RPM mapping
                self.rpm_mapping = dict(zip(real_speed['Y'], real_speed['X']))
                self.speed_values = sorted(real_speed['Y'].tolist())
                
                self.get_logger().info(f'Loaded RPM mapping with {len(self.rpm_mapping)} entries')
                self.get_logger().debug(f'Speed range: {min(self.speed_values):.3f} to {max(self.speed_values):.3f} m/s')
                
                # Log a few sample mappings for verification
                sample_speeds = [0.1, 0.25, 0.5, 0.75]
                for s in sample_speeds:
                    if s in self.rpm_mapping:
                        self.get_logger().debug(f'  {s:.2f} m/s → {int(self.rpm_mapping[s])} RPM')
                        
            else:
                self.get_logger().warn('RPM mapping file not found - using default linear mapping')
                self.create_default_rpm_mapping()
                
        except Exception as e:
            self.get_logger().error(f'Failed to load RPM mapping: {e}')
            self.create_default_rpm_mapping()
    
    def create_default_rpm_mapping(self):
        """Create default linear RPM mapping if CSV not available"""
        # Create a default mapping: speed * 1250 = rpm (approximation)
        # This gives more realistic RPM values than speed * 1000
        self.rpm_mapping = {}
        self.speed_values = []
        
        for speed in np.arange(0, 1.01, 0.01):
            speed = round(speed, 3)
            rpm = int(speed * 1250)  # More realistic than 1000
            self.rpm_mapping[speed] = rpm
            self.speed_values.append(speed)
        
        self.get_logger().info('Created default RPM mapping (linear approximation)')
    
    def find_closest_speed(self, target_speed):
        """Find closest available speed value"""
        if not self.speed_values:
            return target_speed
        
        # Handle negative speeds (reverse)
        sign = 1 if target_speed >= 0 else -1
        abs_target = abs(target_speed)
        
        # Find closest match
        abs_diff = [abs(s - abs_target) for s in self.speed_values]
        min_idx = abs_diff.index(min(abs_diff))
        
        return self.speed_values[min_idx] * sign
    
    def setup_socket(self):
        """Setup socket server for robot communication"""
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(1)
            self.socket.settimeout(1.0)
            self.get_logger().info(f'Listening on {self.host}:{self.port}')
            
            # Accept connection in separate thread
            self.accept_thread = threading.Thread(target=self.accept_connection)
            self.accept_thread.daemon = True
            self.accept_thread.start()
            
        except Exception as e:
            self.get_logger().error(f'Socket setup failed: {e}')
    
    def accept_connection(self):
        """Accept robot connection and start communication threads"""
        while self.running:
            try:
                self.client_socket, addr = self.socket.accept()
                self.get_logger().info(f'Robot {self.robot_id} connected from {addr}')
                
                # Update connection status
                self.robot_connected = True
                self.publish_connection_status()
                
                # Start communication threads
                self.send_thread = threading.Thread(target=self.send_commands)
                self.recv_thread = threading.Thread(target=self.receive_data)
                self.send_thread.daemon = True
                self.recv_thread.daemon = True
                self.send_thread.start()
                self.recv_thread.start()
                
                # Wait for threads to finish (robot disconnected)
                self.send_thread.join()
                self.recv_thread.join()
                
                # Update connection status
                self.robot_connected = False
                self.publish_connection_status()
                self.get_logger().warn(f'Robot {self.robot_id} disconnected')
                
            except socket.timeout:
                continue
            except Exception as e:
                self.get_logger().error(f'Accept connection error: {e}')
                self.robot_connected = False
    
    def publish_connection_status(self):
        """Publish current connection status to system coordinator"""
        status_msg = String()
        status_msg.data = "connected" if self.robot_connected else "disconnected"
        self.connection_pub.publish(status_msg)
    
    def cmd_callback(self, msg):
        """Handle velocity commands from control algorithms - convert to robot commands"""
        speed = msg.linear.x  # m/s from control algorithm
        
        # Find closest valid speed
        closest_speed = self.find_closest_speed(speed)
        abs_speed = abs(closest_speed)
        
        # Get RPM from mapping
        if abs_speed in self.rpm_mapping:
            rpm = int(self.rpm_mapping[abs_speed])
        else:
            # Fallback: find nearest speed in mapping
            if self.speed_values:
                # Find closest speed that exists in mapping
                closest_mapped = min(self.speed_values, key=lambda x: abs(x - abs_speed))
                rpm = int(self.rpm_mapping[closest_mapped])
                self.get_logger().debug(
                    f'Speed {abs_speed:.3f} not in mapping, using {closest_mapped:.3f} → {rpm} RPM'
                )
            else:
                # Ultimate fallback
                rpm = int(abs_speed * 1250)
                self.get_logger().warn(f'No RPM mapping available, using approximation: {rpm}')
        
        # Speed as integer (multiply by 1000 as per your protocol)
        speed_int = int(abs_speed * 1000)
        
        # Construct command
        self.current_command = f"{self.command_prefix}{rpm:03d}{speed_int:03d}{self.command_suffix}"
        
        # Debug logging every 10th command
        self._cmd_count += 1
        if self._cmd_count % 10 == 0:
            self.get_logger().debug(
                f'Robot {self.robot_id} command: Speed={speed:.3f}m/s → '
                f'Closest={closest_speed:.3f}m/s → RPM={rpm}, SpeedInt={speed_int}, '
                f'Cmd="{self.current_command}"'
            )
    
    def send_commands(self):
        """Send commands to robot continuously"""
        while self.running and self.client_socket and self.robot_connected:
            try:
                self.client_socket.send(bytes(self.current_command, "utf-8"))
                time.sleep(0.05)  # 50ms delay as in your original code
                
            except Exception as e:
                self.get_logger().error(f'Send error: {e}')
                self.robot_connected = False
                break
    
    def receive_data(self):
        """
        ═══════════════════════════════════════════════════════════════
        MAIN DATA RECEPTION AND PROCESSING - THIS IS WHERE IT HAPPENS
        ═══════════════════════════════════════════════════════════════
        """
        while self.running and self.client_socket and self.robot_connected:
            try:
                # ============ STEP 1: RECEIVE RAW DATA FROM ROBOT ============
                buf = self.client_socket.recv(256)
                if not buf:
                    break
                    
                raw_str = buf.decode("utf-8")
                # Example raw_str: "1;100;0.25,1;105;0.27,1;98;0.23"
                
                # Publish raw data for logging
                raw_msg = String()
                raw_msg.data = raw_str
                self.raw_data_pub.publish(raw_msg)
                
                # ============ STEP 2: PARSE AND PROCESS DATA ============
                self.parse_robot_data(raw_str)
                
            except Exception as e:
                self.get_logger().error(f'Receive error: {e}')
                self.robot_connected = False
                break
    
    def parse_robot_data(self, raw_str):
        """
        ═══════════════════════════════════════════════════════════════
        DATA PARSING AND PROCESSING - CONVERTS RAW DATA TO USABLE DATA
        Modified to include initial position offset
        ═══════════════════════════════════════════════════════════════
        """
        # ============ STEP 1: SPLIT RAW STRING ============
        split_arr = raw_str.split(',')
        # Example: ["1;100;0.25", "1;105;0.27", "1;98;0.23"]
        
        # ============ STEP 2: FILTER BY ROBOT ID PATTERN ============
        if self.robot_id == 1:
            pattern = "^1;.*;.*"      # Robot 1 data starts with "1;"
        elif self.robot_id == 2:
            pattern = "^2;.*;.*"      # Robot 2 data starts with "2;"
        elif self.robot_id == 3:
            pattern = "^4;.*;.*"      # Robot 3 data starts with "4;" (your original design)
        else:
            return
        
        lines = [el for el in split_arr if re.match(pattern, el)]
        parsed = []
        for item in lines:
            parsed.extend(item.split(';'))
        # Example parsed: ["1", "100", "0.25", "1", "105", "0.27"]
        
        # ============ STEP 3: SEPARATE ROBOT IDS FROM DATA ============
        partA, partB = [], []
        for i in range(len(parsed)):
            if i % 3 == 0:
                partB.append(parsed[i])  # robot ID: ["1", "1"]
            else:
                partA.append(parsed[i])  # time, speed: ["100", "0.25", "105", "0.27"]
        
        # ============ STEP 4: SEPARATE TIME AND SPEED VALUES ============
        time_raw, speed_raw = [], []
        for i in range(len(partA)):
            if i % 2 == 0:
                time_raw.append(partA[i])    # ["100", "105"]
            else:
                speed_raw.append(partA[i])   # ["0.25", "0.27"]
        
        # ============ STEP 5: CONVERT TO NUMBERS AND VALIDATE ============
        time_clean, speed_clean = [], []
        for i in range(len(time_raw) - 1):
            try:
                speed_val = float(speed_raw[i])
                time_val = float(time_raw[i])
                
                # Basic validation
                if 0 <= speed_val <= 2.0 and time_val > 0:  # Max 2 m/s seems reasonable
                    speed_clean.append(speed_val)
                    time_clean.append(time_val)
            except (ValueError, IndexError):
                continue
        
        # ============ STEP 6: CALCULATE POSITION WITH INITIAL OFFSET ============
        if time_clean and speed_clean:
            # Calculate distance traveled in this time step
            total_time = sum(time_clean)
            distances = [speed_clean[i] * time_clean[i] for i in range(len(time_clean))]
            total_distance = sum(distances)
            
            # Update cumulative encoder distance
            self.distance_traveled.append(total_distance)
            self.encoder_distance = sum(self.distance_traveled) / 1000.0  # Convert to meters
            
            # IMPORTANT: Add initial position offset to encoder distance
            self.current_position = self.initial_position + self.encoder_distance
            
            # Calculate average speed with outlier rejection
            if len(speed_clean) > 3:
                # Remove outliers if we have enough samples
                mean_speed = np.mean(speed_clean)
                std_speed = np.std(speed_clean)
                filtered_speeds = [s for s in speed_clean 
                                 if abs(s - mean_speed) <= 2 * std_speed]
                if filtered_speeds:
                    self.current_speed = round(np.mean(filtered_speeds), 3)
                else:
                    self.current_speed = round(mean_speed, 3)
            else:
                self.current_speed = round(np.mean(speed_clean), 3)
            
            # ============ STEP 7: PUBLISH PROCESSED DATA TO ROS ============
            speed_msg = Float64()
            speed_msg.data = self.current_speed
            self.speed_pub.publish(speed_msg)  # → Goes to Control Algorithm
            
            pos_msg = Float64()
            pos_msg.data = self.current_position  # Now includes initial offset!
            self.position_pub.publish(pos_msg)  # → Goes to Control Algorithm
            
            # Debug logging every 50 updates
            if len(self.distance_traveled) % 50 == 0:
                self.get_logger().debug(
                    f'Robot {self.robot_id}: Encoder={self.encoder_distance:.3f}m, '
                    f'Position={self.current_position:.3f}m, Speed={self.current_speed:.3f}m/s'
                )
    
    def shutdown(self):
        """Clean shutdown"""
        self.running = False
        self.robot_connected = False
        if self.client_socket:
            try:
                # Send stop command before closing
                stop_command = f"{self.command_prefix}000000{self.command_suffix}"
                self.client_socket.send(bytes(stop_command, "utf-8"))
                time.sleep(0.1)  # Give time for stop command
            except:
                pass
            self.client_socket.close()
        if self.socket:
            self.socket.close()

def main():
    rclpy.init()
    
    import sys
    
    # Get parameters from command line or use defaults
    if len(sys.argv) >= 5:
        robot_id = int(sys.argv[1])
        port = int(sys.argv[2])
        prefix = sys.argv[3]
        suffix = sys.argv[4]
    else:
        # Default to Robot 1
        robot_id = 1
        port = 56789
        prefix = "FF"
        suffix = "E"
    
    robot_interface = RobotInterfaceNode(robot_id, port, prefix, suffix)
    
    try:
        rclpy.spin(robot_interface)
    except KeyboardInterrupt:
        pass
    finally:
        robot_interface.shutdown()
        robot_interface.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()