#!/usr/bin/env python3
"""
Residual Learning Node - Neural Network for Speed Command Correction
Learns the residual between commanded and actual speeds to improve control accuracy

Neural Network Inputs:
- Command speed (0-1 m/s) - the desired speed from MPC
- Wheel speed difference (0-400) - difference between left/right wheels
- Battery voltage (0-5.5V) - affects motor response

Output:
- Speed residual (actual - commanded) to be added to future commands
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String, Bool
from geometry_msgs.msg import Twist
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import threading
import time
import os

class ResidualNN(nn.Module):
    """Simple feedforward network for residual prediction"""
    def __init__(self, input_dim=3, hidden_dim=32, output_dim=1):
        super(ResidualNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        return x

class ResidualLearningNode(Node):
    def __init__(self):
        super().__init__('residual_learning_node')
        
        # Learning parameters
        self.startup_delay = 10.0  # Wait 10s for system startup
        self.training_duration = 100.0  # Train for 100s
        self.batch_size = 32
        self.learning_rate = 0.005  # Increased for better high-speed performance
        self.buffer_size = 5000
        
        # Data buffers for each robot
        self.data_buffers = {
            1: deque(maxlen=self.buffer_size),
            2: deque(maxlen=self.buffer_size),
            3: deque(maxlen=self.buffer_size)
        }
        
        # Neural networks for each robot
        self.models = {
            1: ResidualNN(),
            2: ResidualNN(),
            3: ResidualNN()
        }
        
        # Optimizers
        self.optimizers = {
            rid: optim.Adam(self.models[rid].parameters(), lr=self.learning_rate)
            for rid in [1, 2, 3]
        }
        
        # State tracking
        self.system_active = False
        self.learning_active = False
        self.correction_active = False
        self.start_time = None
        
        # Latest data storage
        self.latest_speed_diff = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_battery = {1: 5.0, 2: 5.0, 3: 5.0}
        self.latest_cmd_speed = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_actual_speed = {1: 0.0, 2: 0.0, 3: 0.0}
        
        # Corrected command publishers
        self.corrected_cmd_pubs = {}
        for rid in [1, 2, 3]:
            self.corrected_cmd_pubs[rid] = self.create_publisher(
                Twist, f'/robot_{rid}/corrected_cmd_vel', 10)
        
        # Subscribe to system status
        self.create_subscription(
            Bool, '/system/start_control', self.system_status_callback, 10)
        
        # Subscribe to robot data
        for rid in [1, 2, 3]:
            # Raw data containing speed diff and battery
            self.create_subscription(
                String, f'/robot_{rid}/raw_data',
                lambda msg, r=rid: self.raw_data_callback(msg, r), 10)
            
            # Actual speeds
            self.create_subscription(
                Float64, f'/robot_{rid}/actual_speed',
                lambda msg, r=rid: self.speed_callback(msg, r), 10)
            
            # Command velocities from MPC
            self.create_subscription(
                Twist, f'/robot_{rid}/cmd_vel',
                lambda msg, r=rid: self.cmd_callback(msg, r), 10)
        
        # Status publisher
        self.status_pub = self.create_publisher(String, '/learning/status', 10)
        
        # Timer for status updates
        self.status_timer = self.create_timer(5.0, self.publish_status)
        
        # Model save directory
        self.model_dir = os.path.expanduser('~/PERL/models')
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.get_logger().info('Residual Learning Node initialized')
    
    def system_status_callback(self, msg):
        """Handle system start/stop signals"""
        if msg.data and not self.system_active:
            self.system_active = True
            self.start_time = time.time()
            self.get_logger().info('System started - waiting 10s before data collection...')
            
            # Start learning thread
            self.learning_thread = threading.Thread(target=self.learning_loop)
            self.learning_thread.daemon = True
            self.learning_thread.start()
            
        elif not msg.data and self.system_active:
            self.system_active = False
            self.learning_active = False
            self.correction_active = False
            self.save_models()
            self.get_logger().info('System stopped - models saved')
    
    def raw_data_callback(self, msg, robot_id):
        """Parse raw data for battery voltage and wheel speed difference"""
        try:
            # Raw data may contain multiple comma-separated entries
            entries = msg.data.strip().split(',')
            
            for entry in entries:
                if not entry:
                    continue
                    
                # Parse each entry
                # Format: "robot_id;dtime;realspeed;battery;speed_diff"
                parts = entry.strip().split(';')
                if len(parts) >= 5:
                    # Verify this entry is for the correct robot
                    data_robot_id = int(parts[0])
                    
                    # Robot 3 reports as ID 4 in the data
                    expected_id = 4 if robot_id == 3 else robot_id
                    
                    if data_robot_id == expected_id:
                        battery = float(parts[3])
                        speed_diff = float(parts[4])
                        
                        self.latest_battery[robot_id] = battery
                        self.latest_speed_diff[robot_id] = speed_diff
                        
        except Exception as e:
            self.get_logger().debug(f'Error parsing raw data for robot {robot_id}: {e}')
    
    def speed_callback(self, msg, robot_id):
        """Store actual speed"""
        self.latest_actual_speed[robot_id] = msg.data
    
    def cmd_callback(self, msg, robot_id):
        """Intercept and potentially correct command velocities"""
        cmd_speed = msg.linear.x
        self.latest_cmd_speed[robot_id] = cmd_speed
        
        # If correction is active, apply residual correction
        if self.correction_active:
            corrected_speed = self.apply_correction(robot_id, cmd_speed)
            
            # Publish corrected command
            corrected_msg = Twist()
            corrected_msg.linear.x = corrected_speed
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)
        else:
            # Pass through original command
            self.corrected_cmd_pubs[robot_id].publish(msg)
    
    def collect_data(self):
        """Collect training data if learning is active"""
        if not self.learning_active:
            return
        
        for rid in [1, 2, 3]:
            # Only collect if we have valid data
            if (self.latest_cmd_speed[rid] > 0.01 and 
                self.latest_actual_speed[rid] > 0.01):
                
                # Calculate residual (commanded - actual) 
                # If robot is slower than commanded, residual is positive to increase command
                residual = self.latest_cmd_speed[rid] - self.latest_actual_speed[rid]
                
                # Normalize inputs
                cmd_speed_norm = self.latest_cmd_speed[rid]  # Already in [0, 1] range
                speed_diff_norm = self.latest_speed_diff[rid] / 0.4  # 0-0.4 m/s range
                battery_norm = (self.latest_battery[rid] - 2.75) / 2.75  # Center around 5.5/2
                
                # Store data point
                data_point = {
                    'cmd_speed_norm': cmd_speed_norm,
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'residual': residual,
                    'cmd_speed': self.latest_cmd_speed[rid],
                    'actual_speed': self.latest_actual_speed[rid]
                }
                
                self.data_buffers[rid].append(data_point)
    
    def train_models(self):
        """Train neural networks on collected data"""
        for rid in [1, 2, 3]:
            if len(self.data_buffers[rid]) < self.batch_size:
                continue
            
            # Convert buffer to tensors
            data = list(self.data_buffers[rid])
            
            # Prepare training data
            X = torch.FloatTensor([
                [d['cmd_speed_norm'], d['speed_diff'], d['battery']] for d in data
            ])
            y = torch.FloatTensor([
                [d['residual']] for d in data
            ])
            
            # Mini-batch training
            n_samples = len(data)
            n_batches = n_samples // self.batch_size
            
            total_loss = 0.0
            self.models[rid].train()
            
            for _ in range(min(5, n_batches)):  # Limit training iterations
                # Random batch
                indices = np.random.choice(n_samples, self.batch_size, replace=False)
                X_batch = X[indices]
                y_batch = y[indices]
                
                # Forward pass
                self.optimizers[rid].zero_grad()
                predictions = self.models[rid](X_batch)
                loss = nn.MSELoss()(predictions, y_batch)
                
                # Backward pass
                loss.backward()
                self.optimizers[rid].step()
                
                total_loss += loss.item()
            
            if n_batches > 0:
                avg_loss = total_loss / min(5, n_batches)
                self.get_logger().debug(
                    f'Robot {rid}: Training loss = {avg_loss:.4f}, '
                    f'Buffer size = {len(self.data_buffers[rid])}'
                )
    
    def apply_correction(self, robot_id, cmd_speed):
        """Apply learned residual correction to command"""
        try:
            self.models[robot_id].eval()
            
            # Prepare input
            cmd_speed_norm = cmd_speed  # Already in [0, 1] range
            speed_diff_norm = self.latest_speed_diff[robot_id] / 0.4  # m/s
            battery_norm = (self.latest_battery[robot_id] - 2.75) / 2.75
            
            X = torch.FloatTensor([[cmd_speed_norm, speed_diff_norm, battery_norm]])
            
            # Predict residual
            with torch.no_grad():
                residual = self.models[robot_id](X).item()
            
            # Apply correction with 4x amplification and safety limits
            corrected_speed = cmd_speed + (residual * 4.0)
            corrected_speed = max(0.0, min(1.0, corrected_speed))  # Clamp to [0, 1]
            
            # Log significant corrections
            if abs(residual) > 0.05:
                self.get_logger().debug(
                    f'Robot {robot_id}: Cmd={cmd_speed:.3f}, '
                    f'Residual={residual:.3f}, Corrected={corrected_speed:.3f}'
                )
            
            return corrected_speed
            
        except Exception as e:
            self.get_logger().error(f'Error applying correction: {e}')
            return cmd_speed  # Return original if error
    
    def learning_loop(self):
        """Main learning loop running in separate thread"""
        # Wait for startup delay
        time.sleep(self.startup_delay)
        
        if not self.system_active:
            return
        
        self.learning_active = True
        self.get_logger().info('🎓 Started data collection for learning')
        
        training_start = time.time()
        last_train_time = time.time()
        
        while self.system_active and (time.time() - training_start) < self.training_duration:
            # Collect data
            self.collect_data()
            
            # Train periodically (every 1 second)
            if time.time() - last_train_time > 1.0:
                self.train_models()
                last_train_time = time.time()
            
            time.sleep(0.1)  # 10Hz data collection
        
        if self.system_active:
            # Final training with all data
            self.get_logger().info('📚 Final training with all collected data...')
            for _ in range(10):  # More thorough final training
                self.train_models()
            
            # Activate correction
            self.correction_active = True
            self.learning_active = False
            self.get_logger().info('✅ Learning complete - correction active!')
            self.save_models()
    
    def save_models(self):
        """Save trained models to disk"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_residual_model.pth')
            torch.save({
                'model_state_dict': self.models[rid].state_dict(),
                'optimizer_state_dict': self.optimizers[rid].state_dict(),
                'buffer_size': len(self.data_buffers[rid])
            }, model_path)
            self.get_logger().info(f'Saved model for Robot {rid} to {model_path}')
    
    def load_models(self):
        """Load previously trained models if available"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_residual_model.pth')
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path)
                self.models[rid].load_state_dict(checkpoint['model_state_dict'])
                self.optimizers[rid].load_state_dict(checkpoint['optimizer_state_dict'])
                self.get_logger().info(f'Loaded model for Robot {rid}')
    
    def publish_status(self):
        """Publish learning status"""
        status_msg = String()
        
        if not self.system_active:
            status_msg.data = "inactive"
        elif self.learning_active:
            elapsed = time.time() - self.start_time - self.startup_delay
            status_msg.data = f"learning ({elapsed:.0f}/{self.training_duration}s)"
        elif self.correction_active:
            status_msg.data = "correcting"
        else:
            status_msg.data = "waiting"
        
        self.status_pub.publish(status_msg)

def main():
    rclpy.init()
    node = ResidualLearningNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_models()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
