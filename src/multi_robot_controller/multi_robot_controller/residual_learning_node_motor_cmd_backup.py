#!/usr/bin/env python3
"""
Motor Command Residual Learning Node - Neural Network for Motor Command Correction
Learns the motor command difference (delta_u) to improve control accuracy

Neural Network Inputs:
- Command speed (0-1 m/s) - the desired speed from MPC
- Wheel speed difference (0-400) - difference between left/right wheels
- Battery voltage (0-5.5V) - affects motor response

Output:
- Motor command difference (delta_u) to be added to nominal motor commands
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
    """Simple feedforward network for motor command residual prediction"""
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
    """Local linearization model for dv/du estimation (adapted from PureNN)"""
    def __init__(self, u_bins=8, b_bins=3, alpha=0.01,
                 u_min=0.0, u_max=999.0, b_min=4.3, b_max=5.2,
                 default_slope=1.0/630.0, slope_min=7e-4, slope_max=1.2e-3,
                 min_du=2.0, gaussian_sigma=2.0):
        self.u_bins, self.b_bins = int(u_bins), int(b_bins)
        self.alpha = float(alpha)
        self.u_min, self.u_max = float(u_min), float(u_max)
        self.b_min, self.b_max = float(b_min), float(b_max)
        self.grid = np.full((self.u_bins, self.b_bins), float(default_slope), dtype=float)
        self.count = np.zeros((self.u_bins, self.b_bins), dtype=int)
        # Store samples for median calculation
        self.slope_samples = [[[] for _ in range(self.b_bins)] for _ in range(self.u_bins)]
        self.max_samples = 30  # Keep recent 30 samples per bin
        self.slope_min, self.slope_max = float(slope_min), float(slope_max)
        self.min_du = float(min_du)
        self.gaussian_sigma = float(gaussian_sigma)
        
        # Precompute grid center coordinates for Gaussian weighting
        self.u_centers = np.linspace(self.u_min, self.u_max, self.u_bins)
        self.b_centers = np.linspace(self.b_min, self.b_max, self.b_bins)
        
        # Bin-based confidence tracking (sample count approach)
        # No global confidence - each bin has its own confidence based on sample count

    def _ibin_u(self, u):
        u = np.clip(float(u), self.u_min, self.u_max)
        i = int(np.floor((self.u_bins - 1) * (u - self.u_min) / (self.u_max - self.u_min)))
        return max(0, min(self.u_bins - 1, i))

    def _jbin_b(self, b):
        b = np.clip(float(b), self.b_min, self.b_max)
        j = int(np.floor((self.b_bins - 1) * (b - self.b_min) / (self.b_max - self.b_min)))
        return max(0, min(self.b_bins - 1, j))

    def update(self, u_prev, u_curr, v_prev, v_curr, battery):
        du = float(u_curr) - float(u_prev)
        if abs(du) < self.min_du:
            return self.get_slope(u_curr, battery)
        dv = float(v_curr) - float(v_prev)
        raw = dv / du
        s = float(np.clip(raw, self.slope_min, self.slope_max))
        u_mid = 0.5 * (float(u_prev) + float(u_curr))
        i, j = self._ibin_u(u_mid), self._jbin_b(battery)
        
        # Add sample to buffer
        self.slope_samples[i][j].append(s)
        
        # Keep only recent samples (sliding window)
        if len(self.slope_samples[i][j]) > self.max_samples:
            self.slope_samples[i][j].pop(0)
        
        # Update grid with median of samples
        samples = self.slope_samples[i][j]
        if len(samples) >= 3:
            self.grid[i, j] = float(np.median(samples))
        elif len(samples) > 0:
            self.grid[i, j] = float(np.mean(samples))  # Use mean for small sample sizes
        else:
            self.grid[i, j] = s
            
        self.count[i, j] += 1
        return self.grid[i, j]

    def get_slope(self, u, battery):
        """Gaussian-weighted interpolation across all grid points"""
        u_val = float(np.clip(u, self.u_min, self.u_max))
        b_val = float(np.clip(battery, self.b_min, self.b_max))
        
        # Calculate Gaussian weights for all grid points
        total_weight = 0.0
        weighted_slope = 0.0
        
        for i in range(self.u_bins):
            u_center = self.u_centers[i]
            u_dist = (u_val - u_center) / (self.u_max - self.u_min)  # Normalized distance
            
            for j in range(self.b_bins):
                b_center = self.b_centers[j]
                b_dist = (b_val - b_center) / (self.b_max - self.b_min)  # Normalized distance
                
                # 2D Gaussian weight
                distance_sq = u_dist**2 + b_dist**2
                weight = np.exp(-distance_sq / (2 * self.gaussian_sigma**2))
                
                # Only include bins with actual data, otherwise use default
                if self.count[i, j] > 0:
                    slope = self.grid[i, j]
                else:
                    slope = self.grid[0, 0]  # Use default slope from first bin
                
                weighted_slope += weight * slope
                total_weight += weight
        
        # Normalize and return
        if total_weight > 1e-8:
            return float(weighted_slope / total_weight)
        else:
            return float(self.grid[0, 0])  # Fallback to default
    
    def get_bin_confidence(self, u, battery):
        """Calculate confidence based on sample count for specific (u, battery) operating point"""
        i, j = self._ibin_u(u), self._jbin_b(battery)
        sample_count = self.count[i, j]
        
        # Balanced approach: 3-10-20 samples for 0%-50%-100% confidence
        if sample_count < 3:
            return 0.0  # No confidence
        elif sample_count < 10:
            return (sample_count - 3) / 7.0  # Linear from 0 to 0.5
        elif sample_count < 20:
            return 0.5 + (sample_count - 10) / 20.0  # Linear from 0.5 to 1.0
        else:
            return 1.0  # Full confidence

class ResidualLearningNode(Node):
    def __init__(self):
        super().__init__('residual_learning_node')
        
        # Load motor mapping parameters
        self.load_config()
        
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
        
        # Neural networks for each robot (now with 4 inputs)
        self.models = {
            1: ResidualNN(input_dim=4),
            2: ResidualNN(input_dim=4),
            3: ResidualNN(input_dim=4)
        }
        
        # Optimizers
        self.optimizers = {
            rid: optim.Adam(self.models[rid].parameters(), lr=self.learning_rate)
            for rid in [1, 2, 3]
        }
        
        # Local linearization models for dv/du estimation
        self.local_models = {
            rid: LocalLinearizationModel(default_slope=1.0/self.map_A)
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
        
        # Motor command tracking for dv/du updates
        self.latest_u_sent = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_u_for_slope = {1: None, 2: None, 3: None}
        self.curr_u_for_slope = {1: None, 2: None, 3: None}
        
        # Robot command format (prefix and suffix for each robot)
        self.robot_cmd_format = {
            1: {'prefix': 'FF', 'suffix': 'E'},
            2: {'prefix': 'AA', 'suffix': 'B'},
            3: {'prefix': 'GG', 'suffix': 'H'}
        }
        
        # Corrected command publishers
        self.corrected_cmd_pubs = {}
        # Delta u (motor command correction) publishers
        self.du_hat_pubs = {}
        # dv/du slope publishers
        self.dv_du_pubs = {}
        # Motor command string publishers (NEW - for direct motor commands)
        self.motor_cmd_str_pubs = {}
        for rid in [1, 2, 3]:
            self.corrected_cmd_pubs[rid] = self.create_publisher(
                Twist, f'/robot_{rid}/corrected_cmd_vel', 10)
            self.du_hat_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/du_hat', 10)
            self.dv_du_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/dv_du_slope', 10)
            # NEW: Direct motor command string publisher
            self.motor_cmd_str_pubs[rid] = self.create_publisher(
                String, f'/robot_{rid}/motor_cmd_string', 10)
        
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
        
        # Load any existing models and cycle data
        self.load_models()
        
        self.get_logger().info('Motor Command Residual Learning Node initialized')
        self.get_logger().info(f'Motor map: u = {self.map_A}*v + {self.map_B}')
        self.get_logger().info('📊 Bin-based confidence system active (3-10-20 sample thresholds)')
    
    def load_config(self):
        """Load motor mapping configuration from YAML file"""
        try:
            config_path = os.path.expanduser('~/PERL/src/multi_robot_controller/config/robot_params.yaml')
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            
            motor_map = config.get('control', {}).get('motor_map', {})
            self.map_A = float(motor_map.get('A', 630.0))
            self.map_B = float(motor_map.get('B', 10.0))
        except Exception as e:
            self.get_logger().warn(f'Failed to load config, using defaults: {e}')
            self.map_A = 630.0
            self.map_B = 10.0
    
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
        """Store actual speed and update dv/du model"""
        v_curr = float(msg.data)
        v_prev = float(self.latest_actual_speed[robot_id])
        self.latest_actual_speed[robot_id] = v_curr
        
        # Log bin confidence for debugging (occasionally)
        if self.learning_active or self.correction_active:
            if hasattr(self, '_last_confidence_log_time'):
                if time.time() - self._last_confidence_log_time > 10:  # Every 10 seconds
                    self._log_bin_confidences(robot_id)
                    self._last_confidence_log_time = time.time()
            else:
                self._last_confidence_log_time = time.time()
        
        # Update dv/du model using (prev_u, curr_u) pairs
        pu = self.prev_u_for_slope[robot_id]
        cu = self.curr_u_for_slope[robot_id]
        if self.learning_active and (pu is not None) and (cu is not None):
            self.local_models[robot_id].update(pu, cu, v_prev, v_curr, self.latest_battery[robot_id])
            self.prev_u_for_slope[robot_id] = cu  # Advance prev_u
    
    def cmd_callback(self, msg, robot_id):
        """Intercept and potentially correct command velocities"""
        cmd_speed = msg.linear.x
        self.latest_cmd_speed[robot_id] = cmd_speed
        
        # Calculate motor command (for tracking)
        if self.correction_active:
            corrected_speed = self.apply_correction(robot_id, cmd_speed)
            motor_cmd = self.map_A * corrected_speed + self.map_B
            
            # Publish corrected command
            corrected_msg = Twist()
            corrected_msg.linear.x = corrected_speed
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)
        else:
            # Pass through original command
            motor_cmd = self.map_A * cmd_speed + self.map_B
            self.corrected_cmd_pubs[robot_id].publish(msg)
            
            # Publish 0.0 for du_hat when correction is not active
            du_msg = Float64()
            du_msg.data = 0.0
            self.du_hat_pubs[robot_id].publish(du_msg)
        
        # Track motor commands for dv/du updates
        motor_cmd = float(np.clip(motor_cmd, 0.0, 999.0))
        self.latest_u_sent[robot_id] = motor_cmd
        self.curr_u_for_slope[robot_id] = motor_cmd
        
        # Publish current dv/du slope
        current_slope = self.local_models[robot_id].get_slope(motor_cmd, self.latest_battery[robot_id])
        self.dv_du_pubs[robot_id].publish(Float64(data=float(current_slope)))
    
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
                
                # Calculate velocity residual: commanded - actual
                v_residual = v_cmd - v_real
                
                # Get current motor command for dv/du lookup
                u_current = self.latest_u_sent[rid]
                
                # Get dv/du slope from local model
                dv_du_slope = self.local_models[rid].get_slope(u_current, self.latest_battery[rid])
                
                # Calculate delta_u using dv/du method (physically meaningful)
                # delta_u = velocity_error / (dv/du) with safety clipping
                eps = 1e-5  # Prevent division by very small slopes
                safe_slope = max(abs(dv_du_slope), eps)
                delta_u = v_residual / safe_slope
                
                # Normalize inputs
                v_residual_norm = v_residual / 0.15  # Normalize by typical max residual (~0.15 m/s)
                speed_diff_norm = self.latest_speed_diff[rid] / 0.6  # 0-0.6 m/s range
                battery_norm = (self.latest_battery[rid] - 2.75) / 2.75  # Center around 5.5/2
                cmd_speed_norm = v_cmd / 1.0  # Normalize by max speed (1.0 m/s)
                
                # Store data point
                data_point = {
                    'v_residual_norm': v_residual_norm,
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'cmd_speed_norm': cmd_speed_norm,
                    'target': delta_u,  # Motor command difference (now using dv/du method)
                    'cmd_speed': v_cmd,
                    'actual_speed': v_real,
                    'dv_du_slope': dv_du_slope  # Store for debugging/analysis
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
                [d['v_residual_norm'], d['speed_diff'], d['battery'], d['cmd_speed_norm']] for d in data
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
                self.optimizers[rid].step()
                
                total_loss += loss.item()
            
            if n_batches > 0:
                avg_loss = total_loss / min(5, n_batches)
                self.get_logger().debug(
                    f'Robot {rid}: Training loss = {avg_loss:.4f}, '
                    f'Buffer size = {len(self.data_buffers[rid])}'
                )
    
    def apply_correction(self, robot_id, cmd_speed):
        """Apply learned motor command correction using dv/du method"""
        try:
            self.models[robot_id].eval()
            
            # Calculate velocity residual for prediction
            v_residual = cmd_speed - self.latest_actual_speed[robot_id]
            
            # Prepare input
            v_residual_norm = v_residual / 0.15  # Normalize by typical max residual
            speed_diff_norm = self.latest_speed_diff[robot_id] / 0.6  # m/s
            battery_norm = (self.latest_battery[robot_id] - 2.75) / 2.75
            cmd_speed_norm = cmd_speed / 1.0  # Normalize by max speed
            
            X = torch.FloatTensor([[v_residual_norm, speed_diff_norm, battery_norm, cmd_speed_norm]])
            
            # Predict motor command difference
            with torch.no_grad():
                du_hat = self.models[robot_id](X).item()
            
            # Calculate physical model command
            u_physical = self.map_A * cmd_speed + self.map_B
            
            # Calculate dv/du-based command  
            current_slope = self.local_models[robot_id].get_slope(
                self.latest_u_sent[robot_id], 
                self.latest_battery[robot_id]
            )
            eps = 1e-4
            safe_slope = max(abs(current_slope), eps)
            u_dvdu = self.latest_u_sent[robot_id] + (cmd_speed - self.latest_actual_speed[robot_id]) / safe_slope
            
            # Get bin-specific confidence for current operating point
            confidence = self.local_models[robot_id].get_bin_confidence(
                self.latest_u_sent[robot_id], 
                self.latest_battery[robot_id]
            )
            
            # Blend based on bin-specific confidence
            u_nom = (1 - confidence) * u_physical + confidence * u_dvdu
            
            # Apply correction at motor command level
            u_corr = np.clip(u_nom + du_hat, 0, 999)
            
            # Convert back to velocity
            v_corr = (u_corr - self.map_B) / self.map_A
            
            # Publish du_hat for logging
            du_msg = Float64()
            du_msg.data = du_hat
            self.du_hat_pubs[robot_id].publish(du_msg)
            
            # Log corrections with dv/du and bin confidence information
            if abs(du_hat) > 5.0 or confidence > 0.5:  # Log significant corrections or high confidence
                sample_count = self.local_models[robot_id].count[
                    self.local_models[robot_id]._ibin_u(self.latest_u_sent[robot_id]),
                    self.local_models[robot_id]._jbin_b(self.latest_battery[robot_id])
                ]
                self.get_logger().info(
                    f'Robot {robot_id}: v_cmd={cmd_speed:.3f}, v_residual={v_residual:.3f}, '
                    f'bin_conf={confidence:.1%}({sample_count}), u_phys={u_physical:.0f}, u_dvdu={u_dvdu:.0f}, '
                    f'u_nom={u_nom:.0f}, du_hat={du_hat:.1f}, v_corr={v_corr:.3f}'
                )
            
            # NEW: Generate and publish motor command string with consistent values
            if self.correction_active:
                # Calculate expected velocity using actual dv/du
                v_prev = self.latest_actual_speed[robot_id]
                u_prev = self.prev_u_for_slope[robot_id] if self.prev_u_for_slope[robot_id] is not None else u_nom
                
                # Expected velocity based on actual motor response (dv/du)
                v_expected = v_prev + (u_corr - u_prev) * current_slope
                
                # Ensure non-negative and reasonable bounds
                v_expected = max(0.0, min(1.0, v_expected))
                
                # Generate motor command string
                cmd_format = self.robot_cmd_format[robot_id]
                motor_cmd_str = f"{cmd_format['prefix']}{int(u_corr):03d}{int(v_expected * 1000):03d}{cmd_format['suffix']}"
                
                # Publish the motor command string
                self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))
                
                # Debug log
                if abs(du_hat) > 5.0:
                    self.get_logger().debug(
                        f'Motor cmd string: {motor_cmd_str} (u={int(u_corr)}, v_exp={v_expected:.3f})'
                    )
            
            return v_corr
            
        except Exception as e:
            self.get_logger().error(f'Error applying correction: {e}')
            return cmd_speed  # Return original if error
    
    def _log_bin_confidences(self, robot_id):
        """Log confidence levels for different bins (debugging)"""
        try:
            model = self.local_models[robot_id]
            current_u = self.latest_u_sent[robot_id]
            current_battery = self.latest_battery[robot_id]
            
            # Current bin confidence
            current_conf = model.get_bin_confidence(current_u, current_battery)
            i, j = model._ibin_u(current_u), model._jbin_b(current_battery)
            current_samples = model.count[i, j]
            
            # Count total bins with data
            total_bins_with_data = np.sum(model.count > 0)
            total_samples = np.sum(model.count)
            
            self.get_logger().info(
                f'📊 Robot {robot_id} bin status: current=u{current_u:.0f}/b{current_battery:.1f} '
                f'conf={current_conf:.1%}({current_samples}), total_bins={total_bins_with_data}, '
                f'total_samples={total_samples}'
            )
        except Exception as e:
            self.get_logger().debug(f'Error logging confidences: {e}')
    
    def learning_loop(self):
        """Main learning loop running in separate thread"""
        # Wait for startup delay
        time.sleep(self.startup_delay)
        
        if not self.system_active:
            return
        
        self.learning_active = True
        # Initialize prev_u_for_slope for dv/du tracking
        self.prev_u_for_slope = {1: self.latest_u_sent[1], 2: self.latest_u_sent[2], 3: self.latest_u_sent[3]}
        self.get_logger().info('🎓 Started data collection for motor command learning (dv/du method)')
        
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
            self.get_logger().info('✅ Motor command learning complete - correction active!')
            self.save_models()
    
    def save_models(self):
        """Save trained models to disk"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_motor_cmd_model.pth')
            torch.save({
                'model_state_dict': self.models[rid].state_dict(),
                'optimizer_state_dict': self.optimizers[rid].state_dict(),
                'buffer_size': len(self.data_buffers[rid]),
                'dv_du_grid': self.local_models[rid].grid,
                'dv_du_count': self.local_models[rid].count
            }, model_path)
            total_samples = np.sum(self.local_models[rid].count)
            bins_with_data = np.sum(self.local_models[rid].count > 0)
            self.get_logger().info(
                f'Saved motor command model (bin-based) for Robot {rid} to {model_path} '
                f'(bins: {bins_with_data}, total_samples: {total_samples})'
            )
    
    def load_models(self):
        """Load previously trained models if available"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_motor_cmd_model.pth')
            if os.path.exists(model_path):
                checkpoint = torch.load(model_path)
                self.models[rid].load_state_dict(checkpoint['model_state_dict'])
                self.optimizers[rid].load_state_dict(checkpoint['optimizer_state_dict'])
                # Load dv/du grid if available
                if 'dv_du_grid' in checkpoint:
                    self.local_models[rid].grid = checkpoint['dv_du_grid']
                    self.local_models[rid].count = checkpoint['dv_du_count']
                    
                    total_samples = np.sum(self.local_models[rid].count)
                    bins_with_data = np.sum(self.local_models[rid].count > 0)
                    self.get_logger().info(
                        f'Loaded motor command model (bin-based) for Robot {rid} '
                        f'(bins: {bins_with_data}, total_samples: {total_samples})'
                    )
                else:
                    self.get_logger().info(f'Loaded motor command model for Robot {rid} (no dv/du data)')
    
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