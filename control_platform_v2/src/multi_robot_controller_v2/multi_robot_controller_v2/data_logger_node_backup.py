#!/usr/bin/env python3
"""
Data Logger Node - Records experimental data from all robots
This replaces the data logging part of your original Windows code
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String, Bool
from geometry_msgs.msg import Twist
import pandas as pd
import numpy as np
import os
from datetime import datetime
import json

class DataLoggerNode(Node):
    def __init__(self):
        super().__init__('data_logger')
        
        # Control state - only log when system coordinator activates logging
        self.logging_active = False
        
        # Data storage - same structure as your original code
        self.robot_data = {
            1: {'speeds': [], 'positions': [], 'commands': [], 'timestamps': []},
            2: {'speeds': [], 'positions': [], 'commands': [], 'timestamps': []},
            3: {'speeds': [], 'positions': [], 'commands': [], 'timestamps': []}
        }
        
        # Raw data storage - same as original
        self.raw_data = {1: [], 2: [], 3: []}
        
        # Create data directory
        self.data_dir = os.path.expanduser('~/RCTB/src/multi_robot_controller/data/logs')
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Experiment metadata
        self.experiment_start_time = datetime.now()
        self.experiment_id = self.experiment_start_time.strftime("%Y%m%d_%H%M%S")
        
        # Subscribe to system control signals
        self.start_sub = self.create_subscription(
            Bool, '/system/start_logging', self.start_callback, 10)
        
        # Subscribers for each robot - listen to all robot data
        for robot_id in [1, 2, 3]:
            # Speed data from robot interfaces
            self.create_subscription(
                Float64, f'/robot_{robot_id}/actual_speed',
                lambda msg, rid=robot_id: self.speed_callback(msg, rid), 10)
            
            # Position data from robot interfaces
            self.create_subscription(
                Float64, f'/robot_{robot_id}/position',
                lambda msg, rid=robot_id: self.position_callback(msg, rid), 10)
            
            # Command data from control algorithms
            self.create_subscription(
                Twist, f'/robot_{robot_id}/cmd_vel',
                lambda msg, rid=robot_id: self.command_callback(msg, rid), 10)
            
            # Raw data from robot interfaces
            self.create_subscription(
                String, f'/robot_{robot_id}/raw_data',
                lambda msg, rid=robot_id: self.raw_data_callback(msg, rid), 10)
        
        # Timer for periodic data saving
        self.save_timer = self.create_timer(10.0, self.save_data_periodic)  # Save every 10 seconds
        
        # Timer for data analysis
        self.analysis_timer = self.create_timer(5.0, self.analyze_data)  # Analyze every 5 seconds
        
        self.get_logger().info(f'Data logger initialized - WAITING for start signal')
        self.get_logger().info(f'Experiment ID: {self.experiment_id}')
    
    def start_callback(self, msg):
        """Handle start/stop signals from system coordinator"""
        if msg.data and not self.logging_active:
            self.logging_active = True
            self.experiment_start_time = datetime.now()  # Reset start time
            self.experiment_id = self.experiment_start_time.strftime("%Y%m%d_%H%M%S")
            self.get_logger().info('📊 DATA LOGGING ACTIVATED!')
            self.get_logger().info(f'📝 New Experiment ID: {self.experiment_id}')
        elif not msg.data and self.logging_active:
            self.logging_active = False
            self.save_data()  # Final save when stopping
            self.get_logger().info('📊 Data logging STOPPED - Final data saved')
    
    def speed_callback(self, msg, robot_id):
        """
        ═══════════════════════════════════════════════════════════════
        LOG PROCESSED SPEED DATA FROM ROBOT INTERFACES
        ═══════════════════════════════════════════════════════════════
        """
        if not self.logging_active:
            return
            
        current_time = self.get_clock().now().to_msg()
        self.robot_data[robot_id]['speeds'].append(msg.data)
        self.robot_data[robot_id]['timestamps'].append(current_time.sec + current_time.nanosec * 1e-9)
    
    def position_callback(self, msg, robot_id):
        """
        ═══════════════════════════════════════════════════════════════
        LOG PROCESSED POSITION DATA FROM ROBOT INTERFACES
        ═══════════════════════════════════════════════════════════════
        """
        if not self.logging_active:
            return
            
        self.robot_data[robot_id]['positions'].append(msg.data)
    
    def command_callback(self, msg, robot_id):
        """
        ═══════════════════════════════════════════════════════════════
        LOG COMMAND DATA FROM CONTROL ALGORITHMS
        ═══════════════════════════════════════════════════════════════
        """
        if not self.logging_active:
            return
            
        self.robot_data[robot_id]['commands'].append(msg.linear.x)
    
    def raw_data_callback(self, msg, robot_id):
        """
        ═══════════════════════════════════════════════════════════════
        LOG RAW COMMUNICATION DATA FROM ROBOT INTERFACES
        ═══════════════════════════════════════════════════════════════
        """
        if not self.logging_active:
            return
            
        current_time = self.get_clock().now().to_msg()
        self.raw_data[robot_id].append({
            'timestamp': current_time.sec + current_time.nanosec * 1e-9,
            'data': msg.data  # Raw robot data like "1;100;0.25,1;105;0.27"
        })
    
    def analyze_data(self):
        """Perform real-time data analysis - similar to your original monitoring"""
        if not self.logging_active:
            return
            
        try:
            # Calculate headways - same logic as original
            headways = {}
            
            # Robot 2 to Robot 1 headway
            if (len(self.robot_data[1]['positions']) > 0 and 
                len(self.robot_data[2]['positions']) > 0):
                
                pos1 = self.robot_data[1]['positions'][-1] if self.robot_data[1]['positions'] else 0
                pos2 = self.robot_data[2]['positions'][-1] if self.robot_data[2]['positions'] else 0
                headways['robot_2_to_1'] = pos1 - pos2
            
            # Robot 3 to Robot 2 headway
            if (len(self.robot_data[2]['positions']) > 0 and 
                len(self.robot_data[3]['positions']) > 0):
                
                pos2 = self.robot_data[2]['positions'][-1] if self.robot_data[2]['positions'] else 0
                pos3 = self.robot_data[3]['positions'][-1] if self.robot_data[3]['positions'] else 0
                headways['robot_3_to_2'] = pos2 - pos3
            
            # Log analysis results
            if headways:
                self.get_logger().info(f'Current headways: {headways}')
                
                # Check for safety violations - same safety monitoring as original
                for key, headway in headways.items():
                    if headway < 0.5:  # Safety threshold
                        self.get_logger().warn(f'LOW HEADWAY WARNING: {key} = {headway:.3f}m')
        
        except Exception as e:
            self.get_logger().error(f'Analysis error: {e}')
    
    def save_data_periodic(self):
        """Periodically save data to files"""
        if not self.logging_active:
            return
            
        try:
            self.save_data()
            self.get_logger().info('💾 Data saved successfully')
        except Exception as e:
            self.get_logger().error(f'Failed to save data: {e}')
    
    def save_data(self):
        """Save all collected data to CSV files - same format as your original data output"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save individual robot data - same format as original
        for robot_id in [1, 2, 3]:
            data = self.robot_data[robot_id]
            
            if not data['speeds']:  # Skip if no data
                continue
                
            # Create DataFrame - same structure as original data
            max_len = max(
                len(data['speeds']),
                len(data['positions']),
                len(data['commands']),
                len(data['timestamps'])
            )
            
            # Pad lists to same length
            speeds = data['speeds'] + [np.nan] * (max_len - len(data['speeds']))
            positions = data['positions'] + [np.nan] * (max_len - len(data['positions']))
            commands = data['commands'] + [np.nan] * (max_len - len(data['commands']))
            timestamps = data['timestamps'] + [np.nan] * (max_len - len(data['timestamps']))
            
            df = pd.DataFrame({
                'timestamp': timestamps,
                'speed': speeds,
                'position': positions,
                'command': commands
            })
            
            # Save to CSV - same format as original
            filename = f'robot_{robot_id}_data_{self.experiment_id}.csv'
            filepath = os.path.join(self.data_dir, filename)
            df.to_csv(filepath, index=False)
        
        # Save combined analysis data
        self.save_analysis_data(timestamp)
        
        # Save raw communication data
        self.save_raw_data(timestamp)
    
    def save_analysis_data(self, timestamp):
        """Save analysis and comparison data - similar to your original analysis output"""
        try:
            analysis_data = []
            
            # Calculate metrics for each time step - same analysis as original
            min_len = min(
                len(self.robot_data[1]['positions']) if self.robot_data[1]['positions'] else 0,
                len(self.robot_data[2]['positions']) if self.robot_data[2]['positions'] else 0,
                len(self.robot_data[3]['positions']) if self.robot_data[3]['positions'] else 0
            )
            
            if min_len == 0:
                return
            
            for i in range(min_len):
                pos1 = self.robot_data[1]['positions'][i]
                pos2 = self.robot_data[2]['positions'][i] if i < len(self.robot_data[2]['positions']) else np.nan
                pos3 = self.robot_data[3]['positions'][i] if i < len(self.robot_data[3]['positions']) else np.nan
                
                speed1 = self.robot_data[1]['speeds'][i] if i < len(self.robot_data[1]['speeds']) else np.nan
                speed2 = self.robot_data[2]['speeds'][i] if i < len(self.robot_data[2]['speeds']) else np.nan
                speed3 = self.robot_data[3]['speeds'][i] if i < len(self.robot_data[3]['speeds']) else np.nan
                
                analysis_data.append({
                    'step': i,
                    'robot_1_position': pos1,
                    'robot_2_position': pos2,
                    'robot_3_position': pos3,
                    'robot_1_speed': speed1,
                    'robot_2_speed': speed2,
                    'robot_3_speed': speed3,
                    'headway_2_to_1': pos1 - pos2 if not np.isnan(pos2) else np.nan,
                    'headway_3_to_2': pos2 - pos3 if not (np.isnan(pos2) or np.isnan(pos3)) else np.nan,
                    'speed_diff_2_to_1': speed1 - speed2 if not (np.isnan(speed1) or np.isnan(speed2)) else np.nan,
                    'speed_diff_3_to_2': speed2 - speed3 if not (np.isnan(speed2) or np.isnan(speed3)) else np.nan
                })
            
            # Save analysis DataFrame
            analysis_df = pd.DataFrame(analysis_data)
            filename = f'multi_robot_analysis_{self.experiment_id}.csv'
            filepath = os.path.join(self.data_dir, filename)
            analysis_df.to_csv(filepath, index=False)
            
        except Exception as e:
            self.get_logger().error(f'Failed to save analysis data: {e}')
    
    def save_raw_data(self, timestamp):
        """Save raw communication data - same as original raw data storage"""
        try:
            for robot_id in [1, 2, 3]:
                if self.raw_data[robot_id]:
                    filename = f'robot_{robot_id}_raw_{self.experiment_id}.json'
                    filepath = os.path.join(self.data_dir, filename)
                    
                    with open(filepath, 'w') as f:
                        json.dump(self.raw_data[robot_id], f, indent=2)
        
        except Exception as e:
            self.get_logger().error(f'Failed to save raw data: {e}')
    
    def generate_experiment_report(self):
        """Generate a summary report of the experiment"""
        try:
            report = {
                'experiment_id': self.experiment_id,
                'start_time': self.experiment_start_time.isoformat(),
                'end_time': datetime.now().isoformat(),
                'duration_seconds': (datetime.now() - self.experiment_start_time).total_seconds(),
                'robots': {}
            }
            
            for robot_id in [1, 2, 3]:
                data = self.robot_data[robot_id]
                
                if data['speeds']:
                    report['robots'][robot_id] = {
                        'total_samples': len(data['speeds']),
                        'max_speed': max(data['speeds']),
                        'min_speed': min(data['speeds']),
                        'avg_speed': np.mean(data['speeds']),
                        'final_position': data['positions'][-1] if data['positions'] else 0
                    }
            
            # Save report
            report_filename = f'experiment_report_{self.experiment_id}.json'
            report_filepath = os.path.join(self.data_dir, report_filename)
            
            with open(report_filepath, 'w') as f:
                json.dump(report, f, indent=2)
            
            self.get_logger().info(f'📋 Experiment report saved: {report_filename}')
            
        except Exception as e:
            self.get_logger().error(f'Failed to generate report: {e}')
    
    def shutdown_callback(self):
        """Called when node is shutting down"""
        self.get_logger().info('📊 Shutting down data logger...')
        if self.logging_active:
            self.save_data()
            self.generate_experiment_report()
        self.get_logger().info('📊 Data logger shutdown complete')

def main():
    rclpy.init()
    
    data_logger = DataLoggerNode()
    
    try:
        rclpy.spin(data_logger)
    except KeyboardInterrupt:
        pass
        data_logger.shutdown_callback()
        data_logger.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()