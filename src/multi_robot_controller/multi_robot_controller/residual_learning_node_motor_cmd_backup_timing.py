#!/usr/bin/env python3
"""
Physical Enhanced Residual Learning (PERL) Node - Direct du/dv Implementation
Learns velocity-space residuals and uses du/dv for direct motor command calculation

Architecture:
1. Physical model provides base velocity-to-motor mapping (u = 630*v + 10)
2. NN learns velocity residual (difference between commanded and actual)
3. Corrected velocity = commanded - predicted_residual
4. du/dv (inverse of dv/du) directly calculates motor command
5. Motor command = v_corrected * du/dv (simple direct computation)

Data Flow:
- Learning Phase: Collect (u, v) pairs → Calculate dv/du slopes → Store in grid
- Correction Phase: NN predicts residual → Calculate du/dv → u = v * du/dv

Key Insight:
- The learned du/dv at each operating point implicitly captures the full
  motor-velocity relationship including any offsets or nonlinearities
- No need for reference points or incremental updates

Neural Network:
- Input: velocity residual, wheel speed diff, battery, commanded speed
- Output: Predicted velocity residual (how much actual differs from commanded)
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

class VelocityResidualNN(nn.Module):
    """Neural network for predicting velocity residuals"""
    def __init__(self, input_dim=4, hidden_dim=32, output_dim=1):
        super(VelocityResidualNN, self).__init__()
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
    """Local linearization model for dv/du estimation - indexed by speed and battery"""
    def __init__(self, v_bins=8, b_bins=3, alpha=0.01,
                 v_min=0.0, v_max=0.6, b_min=4.3, b_max=5.2,
                 default_slope=1.0/630.0, slope_min=7e-4, slope_max=1.2e-3,
                 min_du=2.0, gaussian_sigma=2.0):
        self.v_bins, self.b_bins = int(v_bins), int(b_bins)
        self.alpha = float(alpha)
        self.v_min, self.v_max = float(v_min), float(v_max)  # Speed range instead of motor range
        self.b_min, self.b_max = float(b_min), float(b_max)
        self.grid = np.full((self.v_bins, self.b_bins), float(default_slope), dtype=float)
        self.count = np.zeros((self.v_bins, self.b_bins), dtype=int)
        # Store samples for median calculation
        self.slope_samples = [[[] for _ in range(self.b_bins)] for _ in range(self.v_bins)]
        self.max_samples = 30  # Keep recent 30 samples per bin
        self.slope_min, self.slope_max = float(slope_min), float(slope_max)
        self.min_du = float(min_du)
        self.gaussian_sigma = float(gaussian_sigma)
        
        # Precompute grid center coordinates for Gaussian weighting
        self.v_centers = np.linspace(self.v_min, self.v_max, self.v_bins)  # Speed centers
        self.b_centers = np.linspace(self.b_min, self.b_max, self.b_bins)
        
    def _ibin_v(self, v):
        """Get speed bin index"""
        v = np.clip(float(v), self.v_min, self.v_max)
        i = int(np.floor((self.v_bins - 1) * (v - self.v_min) / (self.v_max - self.v_min)))
        return max(0, min(self.v_bins - 1, i))

    def _jbin_b(self, b):
        b = np.clip(float(b), self.b_min, self.b_max)
        j = int(np.floor((self.b_bins - 1) * (b - self.b_min) / (self.b_max - self.b_min)))
        return max(0, min(self.b_bins - 1, j))

    def update(self, u_prev, u_curr, v_prev, v_curr, battery):
        du = float(u_curr) - float(u_prev)
        if abs(du) < self.min_du:
            return self.get_slope(v_curr, battery)  # Use speed for lookup
        dv = float(v_curr) - float(v_prev)
        raw = dv / du
        s = float(max(0.0, raw))  # Only ensure slope is not negative
        v_mid = 0.5 * (float(v_prev) + float(v_curr))  # Use speed midpoint for binning
        i, j = self._ibin_v(v_mid), self._jbin_b(battery)
        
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
            self.grid[i, j] = float(np.mean(samples))
        else:
            self.grid[i, j] = s
            
        self.count[i, j] += 1
        return self.grid[i, j]

    def get_slope(self, v, battery):
        """Gaussian-weighted interpolation across all grid points - now using speed"""
        v_val = float(np.clip(v, self.v_min, self.v_max))
        b_val = float(np.clip(battery, self.b_min, self.b_max))
        
        # Calculate Gaussian weights for all grid points
        total_weight = 0.0
        weighted_slope = 0.0
        
        for i in range(self.v_bins):
            v_center = self.v_centers[i]
            v_dist = (v_val - v_center) / (self.v_max - self.v_min)
            
            for j in range(self.b_bins):
                b_center = self.b_centers[j]
                b_dist = (b_val - b_center) / (self.b_max - self.b_min)
                
                # 2D Gaussian weight
                distance_sq = v_dist**2 + b_dist**2
                weight = np.exp(-distance_sq / (2 * self.gaussian_sigma**2))
                
                # Only include bins with actual data
                if self.count[i, j] > 0:
                    slope = self.grid[i, j]
                else:
                    slope = self.grid[0, 0]  # Use default slope
                
                weighted_slope += weight * slope
                total_weight += weight
        
        # Normalize and return
        if total_weight > 1e-8:
            return float(weighted_slope / total_weight)
        else:
            return float(self.grid[0, 0])  # Fallback to default
    
    def get_bin_confidence(self, v, battery):
        """Calculate confidence based on sample count - now using speed"""
        i, j = self._ibin_v(v), self._jbin_b(battery)
        sample_count = self.count[i, j]
        
        if sample_count < 3:
            return 0.0
        elif sample_count < 10:
            return (sample_count - 3) / 7.0
        elif sample_count < 20:
            return 0.5 + (sample_count - 10) / 20.0
        else:
            return 1.0

class PERLNode(Node):
    def __init__(self):
        super().__init__('perl_residual_learning_node')
        
        # Load motor mapping parameters
        self.load_config()
        
        # Learning parameters
        self.startup_delay = 10.0  # Wait for system startup
        self.training_duration = 100.0  # Train for 100s
        self.batch_size = 32
        self.learning_rate = 0.001  # Conservative learning rate
        self.buffer_size = 5000
        
        # Data buffers for each robot
        self.data_buffers = {
            1: deque(maxlen=self.buffer_size),
            2: deque(maxlen=self.buffer_size),
            3: deque(maxlen=self.buffer_size)
        }
        
        # Neural networks for velocity residual prediction
        self.models = {
            1: VelocityResidualNN(input_dim=4),
            2: VelocityResidualNN(input_dim=4),
            3: VelocityResidualNN(input_dim=4)
        }
        
        # Optimizers
        self.optimizers = {
            rid: optim.Adam(self.models[rid].parameters(), lr=self.learning_rate)
            for rid in [1, 2, 3]
        }
        
        # Local linearization models for dv/du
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
        
        # Robot command format
        self.robot_cmd_format = {
            1: {'prefix': 'FF', 'suffix': 'E'},
            2: {'prefix': 'AA', 'suffix': 'B'},
            3: {'prefix': 'GG', 'suffix': 'H'}
        }
        
        # Publishers
        self.corrected_cmd_pubs = {}
        self.v_residual_pubs = {}
        self.dv_du_pubs = {}
        self.du_dv_pubs = {}  # Add du/dv publisher
        self.motor_cmd_str_pubs = {}
        for rid in [1, 2, 3]:
            self.corrected_cmd_pubs[rid] = self.create_publisher(
                Twist, f'/robot_{rid}/corrected_cmd_vel', 10)
            self.v_residual_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/v_residual_predicted', 10)
            self.dv_du_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/dv_du_slope', 10)
            self.du_dv_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/du_dv_slope', 10)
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
        
        # Load any existing models
        self.load_models()
        
        self.get_logger().info('PERL Node initialized - Physical Enhanced Residual Learning')
        self.get_logger().info(f'Motor map: u = {self.map_A}*v + {self.map_B}')
    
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
            self.get_logger().info('System started - waiting for startup delay...')
            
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
        """Store actual speed and update dv/du model"""
        v_curr = float(msg.data)
        v_prev = float(self.latest_actual_speed[robot_id])
        self.latest_actual_speed[robot_id] = v_curr
        
        # Update dv/du model using (prev_u, curr_u) pairs
        pu = self.prev_u_for_slope[robot_id]
        cu = self.curr_u_for_slope[robot_id]
        if self.learning_active and (pu is not None) and (cu is not None):
            self.local_models[robot_id].update(pu, cu, v_prev, v_curr, self.latest_battery[robot_id])
            self.prev_u_for_slope[robot_id] = cu  # Advance prev_u
    
    def cmd_callback(self, msg, robot_id):
        """Intercept and apply PERL correction to command velocities"""
        cmd_speed = msg.linear.x
        self.latest_cmd_speed[robot_id] = cmd_speed
        
        if self.correction_active:
            # Apply PERL correction
            self.apply_perl_correction(robot_id, cmd_speed)
        else:
            # During learning phase: pass through original command
            motor_cmd = self.map_A * cmd_speed + self.map_B
            motor_cmd = float(np.clip(motor_cmd, 0.0, 999.0))
            
            # Track motor commands for dv/du updates
            self.latest_u_sent[robot_id] = motor_cmd
            self.curr_u_for_slope[robot_id] = motor_cmd
            
            # Generate motor command string for learning phase
            cmd_format = self.robot_cmd_format[robot_id]
            speed_int = int(cmd_speed * 1000)  # Use original MPC speed
            motor_cmd_str = f"{cmd_format['prefix']}{int(motor_cmd):03d}{speed_int:03d}{cmd_format['suffix']}"
            
            # Publish motor command string even during learning
            self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))
            
            # Pass through original command
            self.corrected_cmd_pubs[robot_id].publish(msg)
            
            # Publish zero residual prediction during learning
            self.v_residual_pubs[robot_id].publish(Float64(data=0.0))
        
        # Publish current dv/du slope (use current commanded speed for lookup)
        current_slope = self.local_models[robot_id].get_slope(
            self.latest_cmd_speed[robot_id],  # Use speed, not motor command
            self.latest_battery[robot_id]
        )
        self.dv_du_pubs[robot_id].publish(Float64(data=float(current_slope)))
    
    def collect_data(self):
        """Collect training data with velocity residual as target"""
        if not self.learning_active:
            return
        
        for rid in [1, 2, 3]:
            # Only collect if we have valid data
            if (self.latest_cmd_speed[rid] > 0.01 and 
                self.latest_actual_speed[rid] > 0.01):
                
                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                
                # Target: velocity residual (actual - commanded)
                # This is what the system actually does vs what we command
                v_residual = v_actual - v_cmd
                
                # Normalize inputs
                v_residual_norm = v_residual / 0.15  # Current residual for context
                speed_diff_norm = self.latest_speed_diff[rid] / 0.6
                battery_norm = (self.latest_battery[rid] - 2.75) / 2.75
                cmd_speed_norm = v_cmd / 1.0
                
                # Store data point with velocity residual as target
                data_point = {
                    'v_residual_norm': v_residual_norm,
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'cmd_speed_norm': cmd_speed_norm,
                    'target': v_residual,  # Velocity space residual
                    'cmd_speed': v_cmd,
                    'actual_speed': v_actual
                }
                
                self.data_buffers[rid].append(data_point)
    
    def train_models(self):
        """Train neural networks to predict velocity residuals"""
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
            
            # Target is velocity residual
            y = torch.FloatTensor([
                [d['target']] for d in data  # v_residual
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
                # Gradient clipping for stability
                torch.nn.utils.clip_grad_norm_(self.models[rid].parameters(), max_norm=1.0)
                self.optimizers[rid].step()
                
                total_loss += loss.item()
            
            if n_batches > 0:
                avg_loss = total_loss / min(5, n_batches)
                self.get_logger().debug(
                    f'Robot {rid}: Training loss = {avg_loss:.6f}, '
                    f'Buffer size = {len(self.data_buffers[rid])}'
                )
    
    def apply_perl_correction(self, robot_id, cmd_speed):
        """Apply PERL correction using direct du/dv method
        
        Flow:
        1. NN predicts velocity residual (how much actual differs from commanded)
        2. Calculate corrected velocity target: v_corrected = cmd_speed - residual
        3. Get dv/du slope at operating point, invert to get du/dv
        4. Direct calculation: u_motor = v_corrected * du/dv
        5. The learned du/dv implicitly captures the full motor-velocity relationship
        """
        try:
            self.models[robot_id].eval()
            
            # Current state
            v_actual = self.latest_actual_speed[robot_id]
            v_residual_current = v_actual - cmd_speed  # Current residual for context
            
            # Prepare NN input
            v_residual_norm = v_residual_current / 0.15
            speed_diff_norm = self.latest_speed_diff[robot_id] / 0.6
            battery_norm = (self.latest_battery[robot_id] - 2.75) / 2.75
            cmd_speed_norm = cmd_speed / 1.0
            
            X = torch.FloatTensor([[v_residual_norm, speed_diff_norm, battery_norm, cmd_speed_norm]])
            
            # NN predicts expected velocity residual
            with torch.no_grad():
                v_residual_predicted = self.models[robot_id](X).item()
            
            # Publish predicted residual for monitoring
            self.v_residual_pubs[robot_id].publish(Float64(data=v_residual_predicted))
            
            # Corrected velocity target (compensate for expected residual)
            # If we expect the actual to be lower than commanded, we command higher
            v_corrected = cmd_speed - v_residual_predicted
            v_corrected = np.clip(v_corrected, 0.0, 1.0)  # Safety limits
            
            # Get current dv/du slope based on corrected speed
            current_slope = self.local_models[robot_id].get_slope(
                v_corrected,  # Use target speed for lookup
                self.latest_battery[robot_id]
            )
            
            # Calculate motor command using direct du/dv method
            eps = 1e-6
            safe_slope = max(abs(current_slope), eps)  # dv/du
            du_dv = 1.0 / safe_slope  # Inverse to get du/dv
            
            # Apply upper bound to du/dv to prevent excessive motor commands
            du_dv = min(du_dv, 1290.0)  # Cap at 1290 (about 2x the nominal value of 630)
            
            # Publish du/dv for monitoring
            self.du_dv_pubs[robot_id].publish(Float64(data=du_dv))
            
            # Direct calculation: u = v_corrected * (du/dv)
            # This assumes the relationship passes through origin
            # The learned du/dv should implicitly account for the system's characteristics
            u_motor = v_corrected * du_dv
            
            # Apply soft clamping with margin for stability
            u_motor = np.clip(u_motor, 0, 999)
            
            # Track motor commands for next dv/du update
            self.latest_u_sent[robot_id] = u_motor
            self.curr_u_for_slope[robot_id] = u_motor
            
            # Calculate expected velocity using physical model for consistency
            v_expected = (u_motor - self.map_B) / self.map_A
            v_expected = np.clip(v_expected, 0, 1.0)
            
            # Generate motor command string
            cmd_format = self.robot_cmd_format[robot_id]
            speed_int = int(v_corrected * 1000)
            motor_cmd_str = f"{cmd_format['prefix']}{int(u_motor):03d}{speed_int:03d}{cmd_format['suffix']}"
            
            # Publish motor command string
            self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))
            
            # Publish corrected velocity command
            corrected_msg = Twist()
            corrected_msg.linear.x = v_corrected
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)
            
            # Log significant corrections
            if abs(v_residual_predicted) > 0.03:  # Significant correction
                confidence = self.local_models[robot_id].get_bin_confidence(
                    v_corrected,  # Use corrected speed for confidence lookup
                    self.latest_battery[robot_id]
                )
                self.get_logger().info(
                    f'PERL R{robot_id}: v_cmd={cmd_speed:.3f}, v_actual={v_actual:.3f}, '
                    f'v_residual_pred={v_residual_predicted:+.3f}, v_corrected={v_corrected:.3f}, '
                    f'u_motor={u_motor:.1f}, dv/du={current_slope:.6f}, du/dv={du_dv:.1f}, conf={confidence:.1%}'
                )
            
        except Exception as e:
            self.get_logger().error(f'Error applying PERL correction: {e}')
            # Fallback to physical model
            motor_cmd = self.map_A * cmd_speed + self.map_B
            motor_cmd = float(np.clip(motor_cmd, 0.0, 999.0))
            self.latest_u_sent[robot_id] = motor_cmd
            self.curr_u_for_slope[robot_id] = motor_cmd
            
            # Pass through original command
            corrected_msg = Twist()
            corrected_msg.linear.x = cmd_speed
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)
    
    def learning_loop(self):
        """Main learning loop running in separate thread"""
        # Wait for startup delay
        time.sleep(self.startup_delay)
        
        if not self.system_active:
            return
        
        self.learning_active = True
        # Initialize prev_u_for_slope for dv/du tracking
        self.prev_u_for_slope = {
            1: self.latest_u_sent[1], 
            2: self.latest_u_sent[2], 
            3: self.latest_u_sent[3]
        }
        self.get_logger().info('Started PERL data collection phase')
        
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
            self.get_logger().info('Final training with all collected data...')
            for _ in range(20):  # More thorough final training
                self.train_models()
            
            # Activate correction
            self.correction_active = True
            self.learning_active = False
            self.get_logger().info('PERL learning complete - correction active!')
            self.save_models()
    
    def save_models(self):
        """Save trained models to disk"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_perl_model.pth')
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
                f'Saved PERL model for Robot {rid} to {model_path} '
                f'(bins: {bins_with_data}, samples: {total_samples})'
            )
    
    def load_models(self):
        """Load previously trained models if available"""
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_perl_model.pth')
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
                        f'Loaded PERL model for Robot {rid} '
                        f'(bins: {bins_with_data}, samples: {total_samples})'
                    )
    
    def publish_status(self):
        """Publish learning status"""
        status_msg = String()
        
        if not self.system_active:
            status_msg.data = "inactive"
        elif self.learning_active:
            elapsed = time.time() - self.start_time - self.startup_delay
            status_msg.data = f"learning ({elapsed:.0f}/{self.training_duration}s)"
        elif self.correction_active:
            status_msg.data = "correcting (PERL active)"
        else:
            status_msg.data = "waiting"
        
        self.status_pub.publish(status_msg)

def main():
    rclpy.init()
    node = PERLNode()
    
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