#!/usr/bin/env python3
"""
Robot Interface Node - Complete Version with Data Parsing
Fixed to handle new 5-field data format with robust validation
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float64, Bool
from geometry_msgs.msg import Twist
import socket
import threading
import re
import numpy as np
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
        self.host = '192.168.1.103'
        
        # Load configuration
        self.load_config()
        
        # Socket setup
        self.socket = None
        self.client_socket = None
        self.running = True
        self.robot_connected = False
        
        # ROS 2 Publishers
        self.speed_pub = self.create_publisher(
            Float64, f'/robot_{robot_id}/actual_speed', 10)
        self.position_pub = self.create_publisher(
            Float64, f'/robot_{robot_id}/position', 10)
        self.raw_data_pub = self.create_publisher(
            String, f'/robot_{robot_id}/raw_data', 10)
        self.connection_pub = self.create_publisher(
            String, f'/robot_{robot_id}/connection_status', 10)
        self.battery_pub = self.create_publisher(
            Float64, f'/robot_{robot_id}/battery_voltage', 10)
        self.wheel_diff_pub = self.create_publisher(
            Float64, f'/robot_{robot_id}/wheel_diff', 10)
        self.sent_cmd_pub = self.create_publisher(
            String, f'/robot_{robot_id}/sent_command', 10)
        
        # ROS 2 Subscribers
        self.cmd_sub = self.create_subscription(
            Twist, f'/robot_{robot_id}/cmd_vel', 
            self.cmd_callback, 10)
        
        # NEW: Subscribe to corrected commands from learning node
        self.corrected_cmd_sub = self.create_subscription(
            Twist, f'/robot_{robot_id}/corrected_cmd_vel',
            self.corrected_cmd_callback, 10)
        
        # NEW: Subscribe to final commands from Newton-Raphson node
        self.final_cmd_sub = self.create_subscription(
            Twist, f'/robot_{robot_id}/final_cmd_vel',
            self.final_cmd_callback, 10)
        
        # Flag to track if Newton-Raphson is active
        self.use_final_commands = False
        
        # Flag to track if we should use corrected commands
        self.use_corrected_commands = False
        
        # Subscribe to learning status
        self.learning_status_sub = self.create_subscription(
            String, '/learning/status',
            self.learning_status_callback, 10)
        
        # NEW: Subscribe to Pure NN motor commands
        self.nn_motor_cmd_sub = self.create_subscription(
            String, f'/robot_{robot_id}/nn_motor_cmd',
            self.nn_motor_cmd_callback, 10)
        
        # NEW: Subscribe to Pure NN active status
        self.pure_nn_active_sub = self.create_subscription(
            Bool, '/pure_nn/active',
            self.pure_nn_active_callback, 10)
        
        # Flag to track if Pure NN is active
        self.use_pure_nn = False
        
        # Robot state variables
        self.current_speed = 0.0
        self.initial_position = self.get_initial_position()
        self.current_position = self.initial_position
        self.encoder_distance = 0.0
        self.distance_traveled = []
        
        # NEW: Store latest battery and speed diff for diagnostics
        self.latest_battery = 5.0  # Default battery voltage
        self.latest_speed_diff = 0.0  # Default speed difference
        
        # Motor mapping
        motor_map = self.config.get('control', {}).get('motor_map', {})
        self.map_A = float(motor_map.get('A', 630.0))
        self.map_B = float(motor_map.get('B', 10.0))
        
        # Start socket server
        self.setup_socket()
        
        # Command to send
        self.current_command = f"{self.command_prefix}000000{self.command_suffix}"
        self._cmd_count = 0
        
        # Timer for connection status
        self.status_timer = self.create_timer(1.0, self.publish_connection_status)
        
        self.get_logger().info(f'Robot {robot_id} interface initialized on port {port}')
        self.get_logger().info(f'Initial position: {self.initial_position:.2f}m')
        self.get_logger().info(f'Motor map: u = {self.map_A}*v + {self.map_B}')
    
    def load_config(self):
        """Load system configuration from YAML file"""
        try:
            config_path = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/config/robot_params.yaml')
            with open(config_path, 'r') as file:
                self.config = yaml.safe_load(file)
        except Exception as e:
            self.get_logger().warn(f'Could not load config: {e}. Using defaults.')
            self.config = {}
    
    def get_initial_position(self):
        """Get initial position for this robot"""
        default_positions = {
            1: 0.0,      # Leader starts at 0
            2: -0.95,    # 0.95m behind robot 1
            3: -1.90     # 0.95m behind robot 2
        }
        
        if self.config:
            try:
                robot_key = f'robot_{self.robot_id}'
                return self.config['robots'][robot_key].get('initial_position', 
                                                           default_positions[self.robot_id])
            except:
                pass
        
        return default_positions.get(self.robot_id, 0.0)
    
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
                
                # Wait for threads to finish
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
        """Publish current connection status"""
        status_msg = String()
        status_msg.data = "connected" if self.robot_connected else "disconnected"
        self.connection_pub.publish(status_msg)
    
    def cmd_callback(self, msg):
        """Handle velocity commands from control algorithms"""
        # Note: We process cmd_vel even when Pure NN is active because the NN needs
        # these velocity commands to generate motor commands
        if not self.use_corrected_commands:
            # When Pure NN is active, we still need to process cmd_vel for the NN to use,
            # but we won't send this command directly to the robot
            if not self.use_pure_nn:
                # Normal operation - generate and use motor command
                speed = msg.linear.x  # m/s
                
                # Apply motor mapping: u = A*v + B
                u_cmd = int(self.map_A * abs(speed) + self.map_B)
                speed_int = int(abs(speed) * 1000)
                
                self.current_command = f"{self.command_prefix}{u_cmd:03d}{speed_int:03d}{self.command_suffix}"
                
                # Debug logging
                self._cmd_count += 1
                if self._cmd_count % 10 == 0:
                    self.get_logger().debug(
                        f'Robot {self.robot_id}: Speed={speed:.3f}m/s → u={u_cmd}, '
                        f'Cmd="{self.current_command}"'
                    )
        # If corrections are active, do NOT overwrite current_command here!
    
    def corrected_cmd_callback(self, msg):
        """Handle corrected velocity commands from learning node"""
        # Only use corrected commands when appropriate and Pure NN is NOT active
        if self.use_corrected_commands and not self.use_pure_nn:
            # Use the corrected command
            speed = msg.linear.x  # m/s
            
            # Apply motor mapping: u = A*v + B
            u_cmd = int(self.map_A * abs(speed) + self.map_B)
            speed_int = int(abs(speed) * 1000)
            
            self.current_command = f"{self.command_prefix}{u_cmd:03d}{speed_int:03d}{self.command_suffix}"
            
            # Debug logging
            self._cmd_count += 1
            if self._cmd_count % 10 == 0:
                self.get_logger().debug(
                    f'Robot {self.robot_id}: Speed={speed:.3f}m/s → u={u_cmd}, '
                    f'Cmd="{self.current_command}" (corrected)'
                )
    
    def learning_status_callback(self, msg):
        """Monitor learning node status"""
        self.use_corrected_commands = (msg.data == "correcting")
        if self.use_corrected_commands:
            self.get_logger().info(f'Robot {self.robot_id}: Using corrected commands from learning node')
    
    def final_cmd_callback(self, msg):
        """Handle final commands from Newton-Raphson node"""
        # Only use final commands when Pure NN is NOT active
        if not self.use_pure_nn:
            speed = msg.linear.x  # m/s
            
            # Apply motor mapping: u = A*v + B
            u_cmd = int(self.map_A * abs(speed) + self.map_B)
            speed_int = int(abs(speed) * 1000)
            
            self.current_command = f"{self.command_prefix}{u_cmd:03d}{speed_int:03d}{self.command_suffix}"
            
            # Debug logging
            self._cmd_count += 1
            if self._cmd_count % 10 == 0:
                self.get_logger().debug(
                    f'Robot {self.robot_id}: Speed={speed:.3f}m/s → u={u_cmd}, '
                    f'Cmd="{self.current_command}" (final)'
                )
        else:
            # Log if final commands are being ignored due to Pure NN
            self.get_logger().debug(
                f'Robot {self.robot_id}: Ignoring final_cmd_vel={msg.linear.x:.3f} (Pure NN active)'
            )
    
    def nn_motor_cmd_callback(self, msg):
        """Handle direct motor commands from Pure NN node"""
        if self.use_pure_nn:
            # Store previous command for debugging
            prev_command = self.current_command
            # Use the NN-generated motor command directly
            self.current_command = msg.data
            
            # Only log first few NN commands to confirm reception
            if not hasattr(self, '_nn_cmd_received_count'):
                self._nn_cmd_received_count = 0
            self._nn_cmd_received_count += 1
            
            if self._nn_cmd_received_count <= 3:
                try:
                    # Parse NN command: "FFxxxyyy" where xxx=motor, yyy=speed*1000
                    motor_val = int(msg.data[2:5])
                    speed_val = int(msg.data[5:8]) / 1000.0
                    self.get_logger().info(f'🤖 Robot {self.robot_id}: First NN commands received - motor={motor_val}, speed={speed_val:.3f} m/s')
                except:
                    pass
            
        else:
            # Log when NN command received but not active - this indicates a problem
            self.get_logger().warn(
                f'Robot {self.robot_id}: ⚠️  Received NN command "{msg.data}" but use_pure_nn=False!'
            )
    
    def pure_nn_active_callback(self, msg):
        """Handle Pure NN activation status"""
        old_state = self.use_pure_nn
        self.use_pure_nn = msg.data
        
        if self.use_pure_nn and not old_state:
            self.get_logger().info(f'Robot {self.robot_id}: *** SWITCHING TO PURE NN CONTROL ***')
            self.get_logger().info(f'Robot {self.robot_id}: Now listening for NN motor commands on /robot_{self.robot_id}/nn_motor_cmd')
        elif not self.use_pure_nn and old_state:
            self.get_logger().info(f'Robot {self.robot_id}: Switching back to linear control')
        
        # Debug log every time we receive the signal
        if self.use_pure_nn:
            self.get_logger().debug(f'Robot {self.robot_id}: NN active signal received (use_pure_nn={self.use_pure_nn})')
    
    def send_commands(self):
        """Send commands to robot continuously"""
        _first_nn_command_logged = False
        while self.running and self.client_socket and self.robot_connected:
            try:
                self.client_socket.send(bytes(self.current_command, "utf-8"))
                
                # Debug log first NN command sent
                if self.use_pure_nn and not _first_nn_command_logged:
                    self.get_logger().info(f'Robot {self.robot_id}: First NN command being sent: "{self.current_command}"')
                    _first_nn_command_logged = True
                
                # Publish what command was actually sent
                sent_msg = String()
                sent_msg.data = self.current_command
                self.sent_cmd_pub.publish(sent_msg)
                
                time.sleep(0.05)  # 50ms delay
                
            except Exception as e:
                self.get_logger().error(f'Send error: {e}')
                self.robot_connected = False
                break
    
    def receive_data(self):
        """Receive and parse data from robot"""
        while self.running and self.client_socket and self.robot_connected:
            try:
                # Receive raw data
                buf = self.client_socket.recv(256)
                if not buf:
                    break
                    
                raw_str = buf.decode("utf-8")
                
                # Publish raw data
                raw_msg = String()
                raw_msg.data = raw_str
                self.raw_data_pub.publish(raw_msg)
                
                # Parse the data
                self.parse_robot_data(raw_str)
                
            except Exception as e:
                self.get_logger().error(f'Receive error: {e}')
                self.robot_connected = False
                break
    
    def parse_robot_data(self, raw_str):
        """Parse robot data - STRICT validation for 5-field format"""
        # Split by comma to get individual data entries
        split_arr = raw_str.split(',')
        
        # Determine expected robot ID in data stream
        expected_id = 4 if self.robot_id == 3 else self.robot_id
        
        # Collect only VALID 5-field data points
        time_data = []
        speed_data = []
        battery_data = []
        speed_diff_data = []
        
        for entry in split_arr:
            # Strip whitespace
            entry = entry.strip()
            if not entry:
                continue
                
            # Split by semicolon
            parts = entry.split(';')
            
            # STRICT: Must have EXACTLY 5 fields
            if len(parts) != 5:
                continue
                
            try:
                # Parse all 5 fields
                robot_id = int(parts[0])
                dtime = float(parts[1])      # milliseconds  
                realspeed = float(parts[2])  # m/s
                battery = float(parts[3])    # volts
                speed_diff = float(parts[4]) # m/s (wheel speed difference)
                
                # STRICT: Verify this is for our robot
                if robot_id != expected_id:
                    continue
                    
                # STRICT: Validate data ranges
                if not (0 <= realspeed <= 2.0):  # Speed must be reasonable
                    continue
                if not (0 < dtime <= 1000):      # Time must be positive and < 1 second
                    continue  
                if not (0 < battery <= 10):      # Battery must be reasonable
                    continue
                if not (-0.5 <= speed_diff <= 0.5):  # Speed diff in m/s must be reasonable
                    continue
                    
                # All validations passed - this is good data
                time_data.append(dtime)
                speed_data.append(realspeed)
                battery_data.append(battery)
                speed_diff_data.append(speed_diff)
                
            except (ValueError, IndexError):
                # Any parsing error means this entry is invalid - skip it
                continue
        
        # Only process if we have valid data
        if not time_data:
            return  # No valid data found
            
        # Process accumulated VALID data - ORIGINAL AVERAGING LOGIC
        # Convert time from ms to seconds
        time_seconds = [t / 1000.0 for t in time_data]
        
        # Calculate distance increments for each data point
        distances = []
        for i in range(len(speed_data)):
            distances.append(speed_data[i] * time_seconds[i])
        
        # Sum up distance traveled in this batch
        total_distance = sum(distances)
        
        # Update cumulative position
        self.distance_traveled.append(total_distance)
        self.encoder_distance = sum(self.distance_traveled)
        self.current_position = self.initial_position + self.encoder_distance
        
        # Average values from all valid samples
        self.current_speed = round(np.mean(speed_data), 3)
        self.latest_battery = round(np.mean(battery_data), 2)
        self.latest_speed_diff = round(np.mean(speed_diff_data), 1)
        
        # Publish processed data
        speed_msg = Float64()
        speed_msg.data = self.current_speed
        self.speed_pub.publish(speed_msg)
        
        pos_msg = Float64()
        pos_msg.data = self.current_position
        self.position_pub.publish(pos_msg)
        
        # NEW: Publish battery and wheel diff
        battery_msg = Float64()
        battery_msg.data = self.latest_battery
        self.battery_pub.publish(battery_msg)
        
        wheel_diff_msg = Float64()
        wheel_diff_msg.data = self.latest_speed_diff
        self.wheel_diff_pub.publish(wheel_diff_msg)
        
        # Debug logging
        if len(self.distance_traveled) % 50 == 0:
            self.get_logger().debug(
                f'Robot {self.robot_id}: Speed={self.current_speed:.3f}m/s, '
                f'Position={self.current_position:.3f}m, '
                f'Battery={self.latest_battery:.2f}V, '
                f'SpeedDiff={self.latest_speed_diff:.3f}m/s, '
                f'Valid samples={len(speed_data)}'
            )
    
    def shutdown(self):
        """Clean shutdown"""
        self.running = False
        self.robot_connected = False
        
        if self.client_socket:
            try:
                stop_command = f"{self.command_prefix}000000{self.command_suffix}"
                self.client_socket.send(bytes(stop_command, "utf-8"))
                time.sleep(0.1)
            except:
                pass
            self.client_socket.close()
            
        if self.socket:
            self.socket.close()

def main():
    rclpy.init()
    
    import sys
    
    if len(sys.argv) >= 5:
        robot_id = int(sys.argv[1])
        port = int(sys.argv[2])
        prefix = sys.argv[3]
        suffix = sys.argv[4]
    else:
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
