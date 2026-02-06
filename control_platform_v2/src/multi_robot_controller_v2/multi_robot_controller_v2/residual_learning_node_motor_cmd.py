#!/usr/bin/env python3
"""
Residual Learning Node - Motor Command Level Correction with dv/du
Learns motor command corrections using local linearization model.

Neural Network learns delta_u such that:
u_corrected = u_nominal + delta_u

Target calculation uses dv/du for proper gradient flow.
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
import yaml

class ResidualNN(nn.Module):
    """Neural network for motor command residual prediction"""
    def __init__(self, input_dim=4, hidden_dim=32, output_dim=1):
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

class LocalLinearizationModel:
    """2D EMA grid for dv/du estimation"""
    def __init__(self, u_bins=20, battery_bins=10, alpha=0.1):
        self.u_bins = u_bins
        self.battery_bins = battery_bins
        self.alpha = alpha  # EMA smoothing factor
        
        # Grid boundaries
        self.u_min, self.u_max = 0, 999
        self.battery_min, self.battery_max = 3.0, 6.0
        
        # Initialize grid with default slope (1/630 based on empirical observations)
        self.dv_du_grid = np.ones((u_bins, battery_bins)) * (1.0/630.0)  # Default slope ~0.00159
        self.sample_count = np.zeros((u_bins, battery_bins))
        
    def get_bin_indices(self, u, battery):
        """Get grid indices for given u and battery"""
        u_idx = int(np.clip((u - self.u_min) / (self.u_max - self.u_min) * (self.u_bins - 1), 
                            0, self.u_bins - 1))
        battery_idx = int(np.clip((battery - self.battery_min) / (self.battery_max - self.battery_min) * (self.battery_bins - 1),
                                  0, self.battery_bins - 1))
        return u_idx, battery_idx
    
    def update(self, u_prev, u_curr, v_prev, v_curr, battery):
        """Update dv/du estimate using EMA"""
        if abs(u_curr - u_prev) < 1e-6:  # Avoid division by zero
            return
            
        # Calculate local slope
        dv_du_local = (v_curr - v_prev) / (u_curr - u_prev)
        
        # Get grid indices for averaging between prev and curr
        u_avg = (u_prev + u_curr) / 2
        u_idx, battery_idx = self.get_bin_indices(u_avg, battery)
        
        # EMA update
        if self.sample_count[u_idx, battery_idx] == 0:
            self.dv_du_grid[u_idx, battery_idx] = dv_du_local
        else:
            self.dv_du_grid[u_idx, battery_idx] = (1 - self.alpha) * self.dv_du_grid[u_idx, battery_idx] + self.alpha * dv_du_local
        
        self.sample_count[u_idx, battery_idx] += 1
    
    def get_slope(self, u, battery):
        """Get estimated dv/du for given u and battery"""
        u_idx, battery_idx = self.get_bin_indices(u, battery)
        return self.dv_du_grid[u_idx, battery_idx]

class ResidualLearningNode(Node):
    def __init__(self):
        super().__init__('residual_learning_node_motor_cmd')
        
        # Load motor mapping configuration
        self.load_config()
        
        # Learning parameters
        self.startup_delay = 10.0  # Wait 10s for system startup
        self.training_duration = 100.0  # Train for 100s
        self.batch_size = 32
        self.learning_rate = 0.003
        self.buffer_size = 5000
        
        # Data buffers for each robot
        self.data_buffers = {
            1: deque(maxlen=self.buffer_size),
            2: deque(maxlen=self.buffer_size),
            3: deque(maxlen=self.buffer_size)
        }
        
        # Neural networks for each robot (4 inputs: v_residual, speed_diff, battery, cmd_speed)
        self.models = {
            1: ResidualNN(input_dim=4),
            2: ResidualNN(input_dim=4),
            3: ResidualNN(input_dim=4)
        }
        
        # Local linearization models for each robot
        self.local_models = {
            1: LocalLinearizationModel(),
            2: LocalLinearizationModel(),
            3: LocalLinearizationModel()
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
        self.latest_u_prev = {1: 0.0, 2: 0.0, 3: 0.0}  # Last sent motor command
        self.latest_u_sent = {1: 0.0, 2: 0.0, 3: 0.0}  # Track what we send
        
        # Corrected command publishers
        self.corrected_cmd_pubs = {}
        # Delta u publishers for monitoring
        self.du_hat_pubs = {}
        for rid in [1, 2, 3]:
            self.corrected_cmd_pubs[rid] = self.create_publisher(
                Twist, f'/robot_{rid}/corrected_cmd_vel', 10)
            self.du_hat_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/du_hat', 10)
        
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
            
            # Last sent motor command
            self.create_subscription(
                Float64, f'/robot_{rid}/sent_command',
                lambda msg, r=rid: self.sent_command_callback(msg, r), 10)
        
        # Status publisher
        self.status_pub = self.create_publisher(String, '/learning/status', 10)
        
        # Timer for status updates
        self.status_timer = self.create_timer(5.0, self.publish_status)
        
        # Model save directory
        self.model_dir = os.path.expanduser('~/PERL/models')
        os.makedirs(self.model_dir, exist_ok=True)
        
        self.get_logger().info('Residual Learning Node (Motor Cmd) initialized with dv/du model')
    
    def load_config(self):
        """Load motor mapping configuration from YAML file"""
        try:
            config_path = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/config/robot_params.yaml')
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
                motor_config = config.get('motor_mapping', {})
                self.map_A = motor_config.get('A', 999.0)
                self.map_B = motor_config.get('B', 0.0)
                self.get_logger().info(f'Loaded motor mapping: A={self.map_A}, B={self.map_B}')
        except Exception as e:
            self.get_logger().warn(f'Could not load config, using defaults: {e}')
            self.map_A = 999.0
            self.map_B = 0.0
    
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
            entries = msg.data.strip().split(',')
            
            for entry in entries:
                if not entry:
                    continue
                    
                # Format: "robot_id;dtime;realspeed;battery;speed_diff"
                parts = entry.strip().split(';')
                if len(parts) >= 5:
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
        """Store actual speed and update local linearization model"""
        v_curr = msg.data
        v_prev = self.latest_actual_speed[robot_id]
        self.latest_actual_speed[robot_id] = v_curr
        
        # Update local linearization model if we have enough change
        if self.learning_active and abs(self.latest_u_sent[robot_id] - self.latest_u_prev[robot_id]) > 1:
            self.local_models[robot_id].update(
                self.latest_u_prev[robot_id],
                self.latest_u_sent[robot_id],
                v_prev,
                v_curr,
                self.latest_battery[robot_id]
            )
    
    def sent_command_callback(self, msg, robot_id):
        """Store the last sent motor command"""
        self.latest_u_prev[robot_id] = msg.data
    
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
            
            # Track what we sent for dv/du updates
            u_sent = self.map_A * corrected_speed + self.map_B
            self.latest_u_sent[robot_id] = u_sent
        else:
            # Pass through original command
            self.corrected_cmd_pubs[robot_id].publish(msg)
            u_sent = self.map_A * cmd_speed + self.map_B
            self.latest_u_sent[robot_id] = u_sent
    
    def collect_data(self):
        """Collect training data if learning is active"""
        if not self.learning_active:
            return
        
        for rid in [1, 2, 3]:
            # Only collect if we have valid data
            if (self.latest_cmd_speed[rid] > 0.01 and 
                self.latest_actual_speed[rid] > 0.01):
                
                v_cmd = self.latest_cmd_speed[rid]
                v_real = self.latest_actual_speed[rid]
                
                # Calculate velocity residual
                v_residual = v_cmd - v_real
                
                # Get local dv/du slope
                u_nom = self.map_A * v_cmd + self.map_B
                dv_du = self.local_models[rid].get_slope(u_nom, self.latest_battery[rid])
                
                # Calculate target delta_u using dv/du
                # We want: v_real + dv_du * delta_u = v_cmd
                # So: delta_u = (v_cmd - v_real) / dv_du
                if abs(dv_du) > 1e-6:  # Avoid division by very small numbers
                    delta_u_target = v_residual / dv_du
                else:
                    delta_u_target = 0.0
                
                # Clamp delta_u to reasonable range
                delta_u_target = np.clip(delta_u_target, -200, 200)
                
                # Normalize inputs
                v_residual_norm = v_residual / 0.15  # Typical max residual
                speed_diff_norm = self.latest_speed_diff[rid] / 0.6  # 0-0.6 m/s range
                battery_norm = (self.latest_battery[rid] - 4.5) / 1.5  # Center around 4.5V
                cmd_speed_norm = v_cmd / 1.0  # Max speed 1.0 m/s
                
                # Store data point
                data_point = {
                    'v_residual_norm': v_residual_norm,
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'cmd_speed_norm': cmd_speed_norm,
                    'target': delta_u_target,  # Motor command correction
                    'cmd_speed': v_cmd,
                    'actual_speed': v_real,
                    'dv_du': dv_du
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
                [d['v_residual_norm'], d['speed_diff'], d['battery'], d['cmd_speed_norm']] 
                for d in data
            ])
            y = torch.FloatTensor([
                [d['target']] for d in data  # delta_u as target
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
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(self.models[rid].parameters(), max_norm=1.0)
                
                self.optimizers[rid].step()
                
                total_loss += loss.item()
            
            if n_batches > 0:
                avg_loss = total_loss / min(5, n_batches)
                self.get_logger().debug(
                    f'Robot {rid}: Training loss = {avg_loss:.4f}, '
                    f'Buffer size = {len(self.data_buffers[rid])}'
                )
    
    def apply_correction(self, robot_id, cmd_speed):
        """Apply learned motor command correction"""
        try:
            self.models[robot_id].eval()
            
            # Calculate velocity residual for prediction
            v_residual = cmd_speed - self.latest_actual_speed[robot_id]
            
            # Prepare input
            v_residual_norm = v_residual / 0.15  # Normalize by typical max residual
            speed_diff_norm = self.latest_speed_diff[robot_id] / 0.6  # m/s
            battery_norm = (self.latest_battery[robot_id] - 4.5) / 1.5
            cmd_speed_norm = cmd_speed / 1.0  # Normalize by max speed
            
            X = torch.FloatTensor([[v_residual_norm, speed_diff_norm, battery_norm, cmd_speed_norm]])
            
            # Predict motor command difference
            with torch.no_grad():
                du_hat = self.models[robot_id](X).item()
            
            # Calculate nominal motor command
            u_nom = self.map_A * cmd_speed + self.map_B
            
            # Apply correction at motor command level
            u_corr = np.clip(u_nom + du_hat, 0, 999)
            
            # Convert back to velocity
            v_corr = (u_corr - self.map_B) / self.map_A
            
            # Publish du_hat for logging
            du_msg = Float64()
            du_msg.data = du_hat
            self.du_hat_pubs[robot_id].publish(du_msg)
            
            # Log significant corrections
            if abs(du_hat) > 10:
                self.get_logger().debug(
                    f'Robot {robot_id}: v_cmd={cmd_speed:.3f}, '
                    f'u_nom={u_nom:.0f}, du_hat={du_hat:.1f}, '
                    f'u_corr={u_corr:.0f}, v_corr={v_corr:.3f}'
                )
            
            return v_corr
            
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
        self.get_logger().info('🎓 Started data collection for motor command learning with dv/du')
        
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
            self.get_logger().info('✅ Motor command learning complete - correction active with dv/du!')
            self.save_models()
    
    def save_models(self):
        """Save trained models to disk"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_motor_cmd_dvdu_model.pth')
            torch.save({
                'model_state_dict': self.models[rid].state_dict(),
                'optimizer_state_dict': self.optimizers[rid].state_dict(),
                'buffer_size': len(self.data_buffers[rid]),
                'dv_du_grid': self.local_models[rid].dv_du_grid,
                'sample_count': self.local_models[rid].sample_count
            }, model_path)
            self.get_logger().info(f'Saved motor command model with dv/du for Robot {rid} to {model_path}')
    
    def load_models(self):
        """Load previously trained models if available"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_motor_cmd_dvdu_model.pth')
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path)
                self.models[rid].load_state_dict(checkpoint['model_state_dict'])
                self.optimizers[rid].load_state_dict(checkpoint['optimizer_state_dict'])
                if 'dv_du_grid' in checkpoint:
                    self.local_models[rid].dv_du_grid = checkpoint['dv_du_grid']
                    self.local_models[rid].sample_count = checkpoint['sample_count']
                self.get_logger().info(f'Loaded motor command model with dv/du for Robot {rid}')
    
    def publish_status(self):
        """Publish learning status"""
        status_msg = String()
        
        if not self.system_active:
            status_msg.data = "inactive"
        elif self.learning_active:
            elapsed = time.time() - self.start_time - self.startup_delay
            status_msg.data = f"learning ({elapsed:.0f}/{self.training_duration}s)"
        elif self.correction_active:
            status_msg.data = "correcting_with_dvdu"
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