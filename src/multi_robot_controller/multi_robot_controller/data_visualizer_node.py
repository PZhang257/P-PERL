#!/usr/bin/env python3
"""
Data Visualizer Node - Real-time plotting for MPC and Learning nodes
Shows what data each control node is receiving to help debug issues
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String
from geometry_msgs.msg import Twist
import matplotlib
matplotlib.use('TkAgg')  # Use TkAgg backend
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from collections import deque
import numpy as np
import threading
import time

class DataVisualizerNode(Node):
    def __init__(self):
        super().__init__('data_visualizer_node')
        
        # Data storage with history
        self.history_length = 300  # 30 seconds at 10Hz
        
        # MPC data (what MPC receives)
        self.mpc_data = {
            1: {'speed': deque(maxlen=self.history_length),
                'position': deque(maxlen=self.history_length),
                'timestamp': deque(maxlen=self.history_length)},
            2: {'speed': deque(maxlen=self.history_length),
                'position': deque(maxlen=self.history_length),
                'timestamp': deque(maxlen=self.history_length)},
            3: {'speed': deque(maxlen=self.history_length),
                'position': deque(maxlen=self.history_length),
                'timestamp': deque(maxlen=self.history_length)}
        }
        
        # Learning node data (what NN Learning receives)
        self.learning_data = {
            1: {'cmd_vel': deque(maxlen=self.history_length),
                'actual_speed': deque(maxlen=self.history_length),
                'battery': deque(maxlen=self.history_length),
                'wheel_diff': deque(maxlen=self.history_length),
                'timestamp': deque(maxlen=self.history_length)},
            2: {'cmd_vel': deque(maxlen=self.history_length),
                'actual_speed': deque(maxlen=self.history_length),
                'battery': deque(maxlen=self.history_length),
                'wheel_diff': deque(maxlen=self.history_length),
                'timestamp': deque(maxlen=self.history_length)},
            3: {'cmd_vel': deque(maxlen=self.history_length),
                'actual_speed': deque(maxlen=self.history_length),
                'battery': deque(maxlen=self.history_length),
                'wheel_diff': deque(maxlen=self.history_length),
                'timestamp': deque(maxlen=self.history_length)}
        }
        
        # Connection status
        self.connection_status = {1: False, 2: False, 3: False}
        
        # Subscribe to all data streams
        self.setup_subscribers()
        
        # Start time
        self.start_time = time.time()
        
        # Plotting setup
        self.setup_plots()
        
        # Lock for thread safety
        self.data_lock = threading.Lock()
        
        self.get_logger().info('Data Visualizer Node initialized')
        self.get_logger().info('Waiting for data on topics...')
        
    def setup_subscribers(self):
        """Subscribe to all relevant topics"""
        for robot_id in [1, 2, 3]:
            # MPC inputs (from robot interface)
            self.create_subscription(
                Float64, f'/robot_{robot_id}/actual_speed',
                lambda msg, rid=robot_id: self.speed_callback(msg, rid), 10)
            
            self.create_subscription(
                Float64, f'/robot_{robot_id}/position',
                lambda msg, rid=robot_id: self.position_callback(msg, rid), 10)
            
            # Learning node inputs
            self.create_subscription(
                Twist, f'/robot_{robot_id}/cmd_vel',
                lambda msg, rid=robot_id: self.cmd_vel_callback(msg, rid), 10)
            
            self.create_subscription(
                Float64, f'/robot_{robot_id}/battery_voltage',
                lambda msg, rid=robot_id: self.battery_callback(msg, rid), 10)
            
            self.create_subscription(
                Float64, f'/robot_{robot_id}/wheel_diff',
                lambda msg, rid=robot_id: self.wheel_diff_callback(msg, rid), 10)
            
            self.create_subscription(
                String, f'/robot_{robot_id}/connection_status',
                lambda msg, rid=robot_id: self.connection_callback(msg, rid), 10)
    
    def get_time(self):
        """Get elapsed time since start"""
        return time.time() - self.start_time
    
    # MPC data callbacks
    def speed_callback(self, msg, robot_id):
        with self.data_lock:
            self.mpc_data[robot_id]['speed'].append(msg.data)
            self.mpc_data[robot_id]['timestamp'].append(self.get_time())
            self.learning_data[robot_id]['actual_speed'].append(msg.data)
            # Log first data received
            if len(self.mpc_data[robot_id]['speed']) == 1:
                self.get_logger().info(f'First speed data received for Robot {robot_id}: {msg.data:.3f} m/s')
    
    def position_callback(self, msg, robot_id):
        with self.data_lock:
            self.mpc_data[robot_id]['position'].append(msg.data)
    
    # Learning node data callbacks
    def cmd_vel_callback(self, msg, robot_id):
        with self.data_lock:
            self.learning_data[robot_id]['cmd_vel'].append(msg.linear.x)
            self.learning_data[robot_id]['timestamp'].append(self.get_time())
    
    def battery_callback(self, msg, robot_id):
        with self.data_lock:
            self.learning_data[robot_id]['battery'].append(msg.data)
    
    def wheel_diff_callback(self, msg, robot_id):
        with self.data_lock:
            self.learning_data[robot_id]['wheel_diff'].append(msg.data)
    
    def connection_callback(self, msg, robot_id):
        with self.data_lock:
            self.connection_status[robot_id] = (msg.data == "connected")
    
    def setup_plots(self):
        """Setup matplotlib figure with subplots"""
        plt.ion()
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.suptitle('Multi-Robot Control Data Visualization', fontsize=16)
        
        # MPC data plots (left column)
        self.ax_mpc_speed = plt.subplot(3, 2, 1)
        self.ax_mpc_position = plt.subplot(3, 2, 3)
        self.ax_mpc_headway = plt.subplot(3, 2, 5)
        
        # Learning node data plots (right column)
        self.ax_learning_speed = plt.subplot(3, 2, 2)
        self.ax_learning_error = plt.subplot(3, 2, 4)
        self.ax_learning_battery = plt.subplot(3, 2, 6)
        
        # Configure axes
        self.ax_mpc_speed.set_title('MPC Input: Robot Speeds')
        self.ax_mpc_speed.set_ylabel('Speed (m/s)')
        self.ax_mpc_speed.grid(True)
        
        self.ax_mpc_position.set_title('MPC Input: Robot Positions')
        self.ax_mpc_position.set_ylabel('Position (m)')
        self.ax_mpc_position.grid(True)
        
        self.ax_mpc_headway.set_title('MPC Calculated: Headways')
        self.ax_mpc_headway.set_ylabel('Headway (m)')
        self.ax_mpc_headway.set_xlabel('Time (s)')
        self.ax_mpc_headway.grid(True)
        
        self.ax_learning_speed.set_title('Learning Input: Cmd vs Actual Speed')
        self.ax_learning_speed.set_ylabel('Speed (m/s)')
        self.ax_learning_speed.grid(True)
        
        self.ax_learning_error.set_title('Learning: Speed Error')
        self.ax_learning_error.set_ylabel('Error (m/s)')
        self.ax_learning_error.grid(True)
        
        self.ax_learning_battery.set_title('Learning Input: Battery & Wheel Diff')
        self.ax_learning_battery.set_ylabel('Battery (V) / Wheel Diff (scaled)')
        self.ax_learning_battery.set_xlabel('Time (s)')
        self.ax_learning_battery.grid(True)
        
        # Enable interactive mode
        plt.ion()
        
        # Create timer for updates instead of animation
        self.update_timer = self.create_timer(0.5, self.update_plots_timer)
        
    def update_plots_timer(self):
        """Timer callback to update plots"""
        self.update_plots(None)
        
    def update_plots(self, frame):
        """Update all plots with latest data"""
        try:
            with self.data_lock:
                # Clear all axes
                for ax in [self.ax_mpc_speed, self.ax_mpc_position, self.ax_mpc_headway,
                          self.ax_learning_speed, self.ax_learning_error, self.ax_learning_battery]:
                    ax.clear()
            
            # Plot MPC data
            for robot_id in [1, 2, 3]:
                speed_data = self.mpc_data[robot_id]['speed']
                pos_data = self.mpc_data[robot_id]['position']
                time_data = self.mpc_data[robot_id]['timestamp']
                
                if len(speed_data) > 0 and len(time_data) > 0:
                    # Ensure speed and timestamp arrays match
                    min_len = min(len(speed_data), len(time_data))
                    if min_len > 0:
                        self.ax_mpc_speed.plot(
                            list(time_data)[:min_len],
                            list(speed_data)[:min_len],
                            label=f'Robot {robot_id}',
                            marker='.' if not self.connection_status[robot_id] else None)
                
                if len(pos_data) > 0 and len(time_data) > 0:
                    # Ensure position and timestamp arrays match
                    min_len = min(len(pos_data), len(time_data))
                    if min_len > 0:
                        self.ax_mpc_position.plot(
                            list(time_data)[:min_len],
                            list(pos_data)[:min_len],
                            label=f'Robot {robot_id}')
            
            # Calculate and plot headways
            headways = {
                '1-2': [],
                '2-3': [],
                'timestamps': []
            }
            
            min_len = min(len(self.mpc_data[1]['position']),
                         len(self.mpc_data[2]['position']),
                         len(self.mpc_data[3]['position']))
            
            for i in range(min_len):
                if len(self.mpc_data[1]['timestamp']) > i:
                    headways['1-2'].append(
                        self.mpc_data[1]['position'][i] - self.mpc_data[2]['position'][i])
                    headways['2-3'].append(
                        self.mpc_data[2]['position'][i] - self.mpc_data[3]['position'][i])
                    headways['timestamps'].append(self.mpc_data[1]['timestamp'][i])
            
            if headways['timestamps']:
                self.ax_mpc_headway.plot(headways['timestamps'], headways['1-2'], 
                                        label='R1-R2', color='blue')
                self.ax_mpc_headway.plot(headways['timestamps'], headways['2-3'], 
                                        label='R2-R3', color='red')
                self.ax_mpc_headway.axhline(y=0.95, color='green', linestyle='--', 
                                           label='Desired (0.95m)')
            
            # Plot Learning node data
            for robot_id in [1, 2, 3]:
                if len(self.learning_data[robot_id]['timestamp']) > 0:
                    # Command vs Actual speed
                    self.ax_learning_speed.plot(
                        self.learning_data[robot_id]['timestamp'],
                        self.learning_data[robot_id]['cmd_vel'],
                        label=f'R{robot_id} Cmd',
                        linestyle='--')
                    self.ax_learning_speed.plot(
                        self.learning_data[robot_id]['timestamp'],
                        self.learning_data[robot_id]['actual_speed'],
                        label=f'R{robot_id} Actual')
                    
                    # Speed error
                    if (len(self.learning_data[robot_id]['cmd_vel']) == 
                        len(self.learning_data[robot_id]['actual_speed'])):
                        errors = [cmd - act for cmd, act in 
                                 zip(self.learning_data[robot_id]['cmd_vel'],
                                     self.learning_data[robot_id]['actual_speed'])]
                        self.ax_learning_error.plot(
                            self.learning_data[robot_id]['timestamp'],
                            errors,
                            label=f'Robot {robot_id}')
                    
                    # Battery and wheel diff
                    if self.learning_data[robot_id]['battery']:
                        self.ax_learning_battery.plot(
                            self.learning_data[robot_id]['timestamp'][-len(self.learning_data[robot_id]['battery']):],
                            self.learning_data[robot_id]['battery'],
                            label=f'R{robot_id} Battery')
                    
                    if self.learning_data[robot_id]['wheel_diff']:
                        # Scale wheel diff for visibility
                        scaled_diff = [wd/100 for wd in self.learning_data[robot_id]['wheel_diff']]
                        self.ax_learning_battery.plot(
                            self.learning_data[robot_id]['timestamp'][-len(scaled_diff):],
                            scaled_diff,
                            label=f'R{robot_id} WheelDiff/100',
                            linestyle=':')
            
            # Re-apply titles and labels
            self.ax_mpc_speed.set_title('MPC Input: Robot Speeds')
            self.ax_mpc_speed.set_ylabel('Speed (m/s)')
            self.ax_mpc_speed.grid(True)
            self.ax_mpc_speed.legend()
            
            self.ax_mpc_position.set_title('MPC Input: Robot Positions')
            self.ax_mpc_position.set_ylabel('Position (m)')
            self.ax_mpc_position.grid(True)
            self.ax_mpc_position.legend()
            
            self.ax_mpc_headway.set_title('MPC Calculated: Headways')
            self.ax_mpc_headway.set_ylabel('Headway (m)')
            self.ax_mpc_headway.set_xlabel('Time (s)')
            self.ax_mpc_headway.grid(True)
            self.ax_mpc_headway.legend()
            
            self.ax_learning_speed.set_title('Learning Input: Cmd vs Actual Speed')
            self.ax_learning_speed.set_ylabel('Speed (m/s)')
            self.ax_learning_speed.grid(True)
            self.ax_learning_speed.legend()
            
            self.ax_learning_error.set_title('Learning: Speed Error')
            self.ax_learning_error.set_ylabel('Error (m/s)')
            self.ax_learning_error.grid(True)
            self.ax_learning_error.legend()
            
            self.ax_learning_battery.set_title('Learning Input: Battery & Wheel Diff')
            self.ax_learning_battery.set_ylabel('Battery (V) / Wheel Diff (scaled)')
            self.ax_learning_battery.set_xlabel('Time (s)')
            self.ax_learning_battery.grid(True)
            self.ax_learning_battery.legend()
            
            # Add connection status
            status_text = 'Connections: '
            for rid in [1, 2, 3]:
                status_text += f'R{rid}:{"✓" if self.connection_status[rid] else "✗"} '
            self.fig.suptitle(f'Multi-Robot Control Data Visualization - {status_text}', 
                             fontsize=16)
            
            plt.tight_layout()
            plt.draw()
            plt.pause(0.001)  # Small pause to allow GUI to update
        except Exception as e:
            # Log error but don't crash - skip this update
            pass
        return []

def main():
    rclpy.init()
    node = DataVisualizerNode()
    
    try:
        # Show the plot window
        plt.show(block=False)
        # Spin the ROS node
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error during execution: {e}")
    finally:
        plt.close('all')
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()