#!/usr/bin/env python3
"""
Physical Enhanced Residual Learning (PERL) Node - Pure Residual Learning
Learns motor command corrections to improve upon the physical model

Architecture:
1. Physical model provides baseline: u = 630*v + 10
2. NN learns motor residual: how much to adjust the physical model
3. Final command = physical_model(v) + learned_residual

Data Flow:
- Learning Phase: Use physical model → Measure actual performance → Learn residual
- Correction Phase: NN predicts residual correction → Apply to physical model

Training Target:
- u_ideal = v_cmd / (learned dv/du slope) 
- motor_residual = u_ideal - u_physical
- NN learns to predict this residual given current conditions

Neural Network:
- Input: velocity residual, wheel speed diff, battery, commanded speed  
- Output: Motor command residual (how much to adjust u_physical)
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

class MotorResidualNN(nn.Module):
    """Neural network for predicting motor command residuals (u_ideal - u_physical)"""
    def __init__(self, input_dim=4, hidden_dim=32, output_dim=1):
        super(MotorResidualNN, self).__init__()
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
                 default_slope=1.0/630.0, slope_min=0.001, slope_max=1.2e-3,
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
        
        # INTEGRAL CORRECTOR PARAMETERS - INCREASED EFFECT
        self.use_integral_corrector = True  # Enable integral correction
        self.Ki = {1: 0.3, 2: 0.3, 3: 0.1}  # Updated Ki for integral corrector
        self.v_error_integral = {1: 0.0, 2: 0.0, 3: 0.0}  # Velocity error integrals
        self.integral_max = 100.0  # Max integral accumulation
        self.integral_decay = 0.998  # SLOWER DECAY: Was 0.995, now 0.998 (remembers longer)
        self.min_v_error_for_integral = 0.003  # LOWER THRESHOLD: Was 0.005, now integrates smaller errors
        
        # Data buffers for each robot
        self.data_buffers = {
            1: deque(maxlen=self.buffer_size),
            2: deque(maxlen=self.buffer_size),
            3: deque(maxlen=self.buffer_size)
        }
        
        # Continuous learning buffers for performance-based learning
        self.performance_buffers = {
            1: deque(maxlen=1000),
            2: deque(maxlen=1000),
            3: deque(maxlen=1000)
        }
        
        # Training step counter for adaptive loss weighting
        self.training_steps = {1: 0, 2: 0, 3: 0}
        
        # Global dv/du tracking for dynamic mapping to [0.001, 0.0016]
        self.dv_du_global_min = float('inf')
        self.dv_du_global_max = float('-inf')
        self.dv_du_target_min = 0.0012
        self.dv_du_target_max = 0.0016
        self.dv_du_has_data = False  # Track if we have any real data yet
        
        # Robot-specific offsets to add after clamping
        # All offsets removed for testing
        self.dv_du_robot_offsets = {
            1: 0.0,  # Robot 1: no offset
            2: 0.0,  # Robot 2: no offset
            3: 0.0   # Robot 3: no offset
        }
        
        # Enable continuous learning after initial phase
        self.continuous_learning = True
        
        # Neural networks for motor command residual prediction
        self.models = {
            1: MotorResidualNN(input_dim=4),
            2: MotorResidualNN(input_dim=4),
            3: MotorResidualNN(input_dim=4)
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
        
        # Store latest training values to republish
        self.latest_target_residual = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_u_ideal = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_u_sent_training = {1: 0.0, 2: 0.0, 3: 0.0}
        
        # Motor command tracking for dv/du updates
        self.latest_u_sent = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_u_for_slope = {1: None, 2: None, 3: None}
        self.curr_u_for_slope = {1: None, 2: None, 3: None}
        
        # MPC-SYNCHRONIZED SAMPLING: Track 10 MPC cycles (1.0s) for dv/du
        self.mpc_cycle_count = {1: 0, 2: 0, 3: 0}  # Count MPC cycles
        self.prev_u_mpc_10cycles = {1: None, 2: None, 3: None}  # u from 10 cycles ago (1.0s)
        self.prev_v_mpc_10cycles = {1: None, 2: None, 3: None}  # v from 10 cycles ago (1.0s)
        self.prev_u_mpc = {1: None, 2: None, 3: None}  # Keep for compatibility
        self.prev_v_mpc = {1: None, 2: None, 3: None}  # Keep for compatibility
        
        # SPEED SYNCHRONIZATION: Buffer recent speed measurements for noise reduction
        self.speed_buffers = {
            1: deque(maxlen=20),  # Keep last 20 speed measurements (~200ms at 100Hz)
            2: deque(maxlen=20), 
            3: deque(maxlen=20)
        }
        self.speed_timestamps = {
            1: deque(maxlen=20),
            2: deque(maxlen=20),
            3: deque(maxlen=20)
        }
        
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
        # New publishers for training data
        self.target_residual_pubs = {}  # NN's training target
        self.u_ideal_pubs = {}  # Ideal motor command (u_ideal)
        self.u_sent_pubs = {}  # Physical model command (u_sent)
        # Integral corrector publishers
        self.integral_correction_pubs = {}  # Integral correction term
        self.v_error_integral_pubs = {}  # V error integral value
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
            # New publishers
            self.target_residual_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/target_residual', 10)
            self.u_ideal_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/u_ideal', 10)
            self.u_sent_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/u_sent', 10)
            # Integral corrector publishers
            self.integral_correction_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/integral_correction', 10)
            self.v_error_integral_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/v_error_integral', 10)
        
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
        
        # Note: MPC-synchronized sampling now happens in cmd_callback - no separate timer needed
        
        # Model save directory
        self.model_dir = os.path.expanduser('~/PERL/models')
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Load any existing models
        self.load_models()
        
        self.get_logger().info('PERL Node initialized - Physical Enhanced Residual Learning (1.0s SYNCHRONIZED + INTEGRAL)')
        self.get_logger().info(f'Motor map: u = {self.map_A}*v + {self.map_B}')
        self.get_logger().info('✅ Synchronized sampling: dv/du measured over 1.0s intervals with speed averaging')
        self.get_logger().info('✅ Each robot uses its own dv/du table for individual learning')
        self.get_logger().info(f'✅ Integral correction enabled: Ki={self.Ki[1]:.3f}, max_integral={self.integral_max:.1f}')
        
    def get_synchronized_speed(self, robot_id, window_ms=10):
        """Get speed synchronized with MPC cycle using recent measurements averaging"""
        if not self.speed_buffers[robot_id]:
            return self.latest_actual_speed[robot_id]  # Fallback to latest
        
        current_time = time.time()
        window_seconds = window_ms / 1000.0
        
        # Get speeds from the last window_ms milliseconds
        recent_speeds = []
        for i, timestamp in enumerate(self.speed_timestamps[robot_id]):
            if current_time - timestamp <= window_seconds:
                recent_speeds.append(self.speed_buffers[robot_id][i])
        
        if recent_speeds:
            # Use median to reduce noise from outliers
            return float(np.median(recent_speeds))
        else:
            # Fallback to most recent speed
            return float(self.speed_buffers[robot_id][-1])
    
    def update_dv_du_mpc_synchronized(self, robot_id):
        """MPC-SYNCHRONIZED: Update dv/du using data from 10 MPC cycles ago (1.0s)"""
        if not self.learning_active:
            return
            
        # Current values at this MPC cycle - SYNCHRONIZED
        u_now = self.latest_u_sent[robot_id]
        v_now = self.get_synchronized_speed(robot_id, window_ms=10)  # Use recent 10ms average
        
        # Increment cycle counter
        self.mpc_cycle_count[robot_id] += 1
        
        # Store current values as "previous" for next cycle
        self.prev_u_mpc[robot_id] = u_now
        self.prev_v_mpc[robot_id] = v_now
        
        # Every 10th cycle (1.0s), update the 10-cycle history and calculate dv/du
        if self.mpc_cycle_count[robot_id] % 10 == 0:
            # Update dv/du with 10-cycle-old data (1.0s interval)
            if (self.prev_u_mpc_10cycles[robot_id] is not None and 
                self.prev_v_mpc_10cycles[robot_id] is not None):
                
                u_prev_10cycles = self.prev_u_mpc_10cycles[robot_id]
                v_prev_10cycles = self.prev_v_mpc_10cycles[robot_id]
                
                # Both du and dv measured over exactly 10 MPC cycles (1.0s)!
                # This should be enough time for even slow robots to reach steady-state
                du = u_now - u_prev_10cycles
                dv = v_now - v_prev_10cycles
                
                if abs(du) >= self.local_models[robot_id].min_du:
                    # Update with 1.0s interval measurements
                    current_slope = self.local_models[robot_id].update(
                        u_prev_10cycles, u_now, v_prev_10cycles, v_now, self.latest_battery[robot_id]
                    )
                    
                    # Update global dv/du range after updating local model
                    self.update_global_dv_du_range()
                    
                    # Debug log for significant slope changes
                    nominal_slope = 1.0 / self.map_A
                    if abs(current_slope - nominal_slope) > 0.0001:
                        self.get_logger().debug(
                            f'R{robot_id} 1.0s-SYNC: du={du:.1f} over 1.0s, dv={dv:.4f} over 1.0s, '
                            f'slope={current_slope:.6f}, battery={self.latest_battery[robot_id]:.2f}V [SPEED_SYNCED]'
                        )
            
            # Store current values for use 10 cycles later (1.0s from now)
            self.prev_u_mpc_10cycles[robot_id] = u_now
            self.prev_v_mpc_10cycles[robot_id] = v_now
    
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
    
    def update_global_dv_du_range(self):
        """Update global min/max across all robot dv/du grids"""
        # Find min and max across all robot grids
        global_min = float('inf')
        global_max = float('-inf')
        has_real_data = False
        
        for rid in [1, 2, 3]:
            grid = self.local_models[rid].grid
            count = self.local_models[rid].count
            
            # Only consider bins with actual data and non-zero slopes
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    if count[i, j] > 0 and grid[i, j] > 1e-6:  # Has real data and non-zero slope
                        has_real_data = True
                        value = grid[i, j]
                        global_min = min(global_min, value)
                        global_max = max(global_max, value)
        
        # Update global tracking if we have data
        if has_real_data:
            self.dv_du_global_min = global_min
            self.dv_du_global_max = global_max
            self.dv_du_has_data = True
            
            # Log updates when range changes significantly
            if not hasattr(self, '_last_logged_range') or \
               abs(self.dv_du_global_min - self._last_logged_range[0]) > 1e-5 or \
               abs(self.dv_du_global_max - self._last_logged_range[1]) > 1e-5:
                self.get_logger().info(
                    f'dv/du global range updated: [{self.dv_du_global_min:.6f}, {self.dv_du_global_max:.6f}]'
                )
                self._last_logged_range = (self.dv_du_global_min, self.dv_du_global_max)
    
    def map_dv_du_to_target_range(self, value):
        """Map dv/du value to target range [0.001, 0.0016]"""
        # If no real data yet, return value in middle of target range
        if not self.dv_du_has_data:
            return 0.0012  # Middle of target range
        
        # If min equals max, return middle of target range
        if self.dv_du_global_max <= self.dv_du_global_min:
            return 0.0012
        
        # Linear mapping from [global_min, global_max] to [target_min, target_max]
        normalized = (value - self.dv_du_global_min) / (self.dv_du_global_max - self.dv_du_global_min)
        mapped = self.dv_du_target_min + normalized * (self.dv_du_target_max - self.dv_du_target_min)
        
        # Ensure within bounds
        return np.clip(mapped, self.dv_du_target_min, self.dv_du_target_max)
    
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
        """Store actual speed with timestamp buffer for synchronized sampling"""
        speed = float(msg.data)
        current_time = time.time()
        
        # Update latest speed
        self.latest_actual_speed[robot_id] = speed
        
        # Add to buffer with timestamp for noise reduction
        self.speed_buffers[robot_id].append(speed)
        self.speed_timestamps[robot_id].append(current_time)
        
        # NOTE: dv/du update moved to cmd_callback for MPC timing alignment
    
    def cmd_callback(self, msg, robot_id):
        """Intercept and apply PERL correction to command velocities"""
        cmd_speed = msg.linear.x
        self.latest_cmd_speed[robot_id] = cmd_speed
        
        # 🔥 MPC-SYNCHRONIZED SAMPLING: Update dv/du on every MPC command
        # This ensures perfect 0.1s alignment with MPC cycle timing
        self.update_dv_du_mpc_synchronized(robot_id)
        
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
            
            # Calculate what speed this motor command represents
            # Using inverse of physical model during learning phase
            speed_from_motor = (motor_cmd - self.map_B) / self.map_A
            speed_from_motor = float(np.clip(speed_from_motor, 0.0, 1.0))
            
            # Generate motor command string for learning phase
            cmd_format = self.robot_cmd_format[robot_id]
            speed_int = int(speed_from_motor * 1000)  # Use speed that matches motor command
            motor_cmd_str = f"{cmd_format['prefix']}{int(motor_cmd):03d}{speed_int:03d}{cmd_format['suffix']}"
            
            # Publish motor command string even during learning
            self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))
            
            # Publish the actual speed being sent (derived from motor command)
            corrected_msg = Twist()
            corrected_msg.linear.x = speed_from_motor  # Speed that matches motor command
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)
            
            # Publish zero residual prediction during learning
            self.v_residual_pubs[robot_id].publish(Float64(data=0.0))
            # Republish latest training data values (avoids zeros in CSV)
            self.target_residual_pubs[robot_id].publish(Float64(data=self.latest_target_residual[robot_id]))
            self.u_ideal_pubs[robot_id].publish(Float64(data=self.latest_u_ideal[robot_id]))
            self.u_sent_pubs[robot_id].publish(Float64(data=self.latest_u_sent_training[robot_id]))
        
        # Publish current dv/du slope (use current commanded speed for lookup)
        raw_slope = self.local_models[robot_id].get_slope(
            self.latest_cmd_speed[robot_id],  # Use speed, not motor command
            self.latest_battery[robot_id]
        )
        # Map to target range for publishing
        mapped_slope = self.map_dv_du_to_target_range(raw_slope)
        
        # Add robot-specific offset
        final_slope = mapped_slope + self.dv_du_robot_offsets[robot_id]
        
        self.dv_du_pubs[robot_id].publish(Float64(data=float(final_slope)))
        
        # Also publish du/dv (inverse) for control purposes
        if final_slope > 1e-6:
            du_dv = 1.0 / final_slope
            self.du_dv_pubs[robot_id].publish(Float64(data=float(du_dv)))
    
    def collect_data(self):
        """Collect training data with velocity residual as target"""
        if not self.learning_active:
            return
        
        # Initial training phase - collect residual-based data
        if not self.correction_active:
            self._collect_residual_data()
        # Continuous learning phase - collect performance-based data  
        else:
            self._collect_performance_data()
    
    def _collect_residual_data(self):
        """Collect data for residual-based learning (initial training)"""
        for rid in [1, 2, 3]:
            # Only collect if we have valid data
            if (self.latest_cmd_speed[rid] > 0.01 and 
                self.latest_actual_speed[rid] > 0.01):
                
                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                
                # What we actually sent during learning (physical model)
                u_sent = self.map_A * v_cmd + self.map_B
                
                # What we should have sent to achieve v_cmd perfectly (Method B)
                battery = self.latest_battery[rid]
                raw_slope = self.local_models[rid].get_slope(v_actual, battery)  # Use v_actual
                mapped_slope = self.map_dv_du_to_target_range(raw_slope)
                
                # Add robot-specific offset
                final_slope = mapped_slope + self.dv_du_robot_offsets[rid]
                
                # Debug logging for mapping verification
                if abs(raw_slope - final_slope) > 1e-6:
                    self.get_logger().debug(
                        f'R{rid} dv/du mapping: raw={raw_slope:.6f} -> mapped={mapped_slope:.6f} -> final={final_slope:.6f} '
                        f'(range=[{self.dv_du_global_min:.6f}, {self.dv_du_global_max:.6f}], offset={self.dv_du_robot_offsets[rid]:.5f})'
                    )
                
                if final_slope > 1e-6:
                    u_ideal = v_cmd / final_slope
                else:
                    u_ideal = u_sent  # Fallback to physical model
                
                # Target: pure motor residual (how much to correct physical model)
                motor_residual = u_ideal - u_sent
                
                # Store latest values
                self.latest_target_residual[rid] = motor_residual
                self.latest_u_ideal[rid] = u_ideal
                self.latest_u_sent_training[rid] = u_sent
                
                # Publish training target and components for CSV logging
                self.target_residual_pubs[rid].publish(Float64(data=motor_residual))
                self.u_ideal_pubs[rid].publish(Float64(data=u_ideal))
                self.u_sent_pubs[rid].publish(Float64(data=u_sent))
                
                # Keep velocity residual for NN input feature
                v_residual = v_actual - v_cmd
                
                # Normalize inputs (keep same features for compatibility)
                v_residual_norm = v_residual / 0.15  # Keep as input feature
                speed_diff_norm = self.latest_speed_diff[rid] / 0.6
                battery_norm = (battery - 2.75) / 2.75
                cmd_speed_norm = v_cmd / 1.0
                
                # Store data point with motor residual as target
                data_point = {
                    'v_residual_norm': v_residual_norm,  # Keep for input feature
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'cmd_speed_norm': cmd_speed_norm,
                    'target': motor_residual,  # Pure residual: u_ideal - u_physical
                    'cmd_speed': v_cmd,
                    'actual_speed': v_actual
                }
                
                self.data_buffers[rid].append(data_point)
    
    def _collect_performance_data(self):
        """Collect data for performance-based learning (continuous phase)"""
        for rid in [1, 2, 3]:
            # Only collect if we have valid data and recent correction
            if (self.latest_cmd_speed[rid] > 0.01 and 
                self.latest_actual_speed[rid] > 0.01 and
                hasattr(self, 'latest_predicted_residual') and
                rid in getattr(self, 'latest_predicted_residual', {})):
                
                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                predicted_residual = self.latest_predicted_residual[rid]
                
                # Calculate the residual target (same as before)
                battery = self.latest_battery[rid]
                raw_slope = self.local_models[rid].get_slope(v_actual, battery)
                mapped_slope = self.map_dv_du_to_target_range(raw_slope)
                
                # Add robot-specific offset
                final_slope = mapped_slope + self.dv_du_robot_offsets[rid]
                
                if final_slope > 1e-6:
                    u_ideal = v_cmd / final_slope
                else:
                    u_ideal = self.map_A * v_cmd + self.map_B
                
                u_sent = self.map_A * v_cmd + self.map_B
                target_residual = u_ideal - u_sent
                
                # Store latest values  
                self.latest_target_residual[rid] = target_residual
                self.latest_u_ideal[rid] = u_ideal
                self.latest_u_sent_training[rid] = u_sent
                
                # Publish continuous learning targets for CSV logging
                self.target_residual_pubs[rid].publish(Float64(data=target_residual))
                self.u_ideal_pubs[rid].publish(Float64(data=u_ideal))
                self.u_sent_pubs[rid].publish(Float64(data=u_sent))
                
                # Normalize inputs (same features as before)
                v_residual = v_actual - v_cmd
                v_residual_norm = v_residual / 0.15
                speed_diff_norm = self.latest_speed_diff[rid] / 0.6
                battery_norm = (battery - 2.75) / 2.75
                cmd_speed_norm = v_cmd / 1.0
                
                # Store data point with both targets
                data_point = {
                    'v_residual_norm': v_residual_norm,
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'cmd_speed_norm': cmd_speed_norm,
                    'target_residual': target_residual,  # For residual loss
                    'predicted_residual': predicted_residual,  # What NN predicted
                    'v_cmd': v_cmd,  # For performance loss
                    'v_actual': v_actual  # For performance loss
                }
                
                self.performance_buffers[rid].append(data_point)
    
    def train_models(self):
        """Train neural networks with combined loss function"""
        for rid in [1, 2, 3]:
            # Initial training phase - use residual data
            if not self.correction_active:
                self._train_residual_phase(rid)
            # Continuous learning phase - use combined loss
            else:
                self._train_continuous_phase(rid)
    
    def _train_residual_phase(self, rid):
        """Train using residual-based loss (initial phase)"""
        if len(self.data_buffers[rid]) < self.batch_size:
            return
            
        # Convert buffer to tensors
        data = list(self.data_buffers[rid])
        
        # Prepare training data
        X = torch.FloatTensor([
            [d['v_residual_norm'], d['speed_diff'], d['battery'], d['cmd_speed_norm']] 
            for d in data
        ])
        
        # Target is motor residual  
        y = torch.FloatTensor([
            [d['target']] for d in data  # motor_residual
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
            self.training_steps[rid] += 1
        
        if n_batches > 0:
            avg_loss = total_loss / min(5, n_batches)
            self.get_logger().debug(
                f'Robot {rid}: Residual loss = {avg_loss:.6f}, '
                f'Buffer size = {len(self.data_buffers[rid])}'
            )
    
    def _train_continuous_phase(self, rid):
        """Train using combined loss function (continuous phase)"""
        if len(self.performance_buffers[rid]) < self.batch_size:
            return
            
        # Convert buffer to tensors
        data = list(self.performance_buffers[rid])
        
        # Prepare training data
        X = torch.FloatTensor([
            [d['v_residual_norm'], d['speed_diff'], d['battery'], d['cmd_speed_norm']] 
            for d in data
        ])
        
        # Target residuals
        y_residual = torch.FloatTensor([
            [d['target_residual']] for d in data
        ])
        
        # Performance targets (velocity tracking)
        v_cmd_tensor = torch.FloatTensor([[d['v_cmd']] for d in data])
        v_actual_tensor = torch.FloatTensor([[d['v_actual']] for d in data])
        
        # Adaptive loss weighting based on training progress
        alpha, beta = self._get_loss_weights(self.training_steps[rid])
        
        # Mini-batch training
        n_samples = len(data)
        n_batches = n_samples // self.batch_size
        
        total_residual_loss = 0.0
        total_performance_loss = 0.0
        total_combined_loss = 0.0
        self.models[rid].train()
        
        for _ in range(min(3, n_batches)):  # Fewer iterations for continuous learning
            # Random batch
            indices = np.random.choice(n_samples, self.batch_size, replace=False)
            X_batch = X[indices]
            y_residual_batch = y_residual[indices]
            v_cmd_batch = v_cmd_tensor[indices]
            v_actual_batch = v_actual_tensor[indices]
            
            # Forward pass
            self.optimizers[rid].zero_grad()
            predicted_residuals = self.models[rid](X_batch)
            
            # Calculate residual accuracy loss
            residual_loss = nn.MSELoss()(predicted_residuals, y_residual_batch)
            
            # Calculate performance loss (velocity tracking)
            # Note: This is a simplified version - in reality v_actual depends on u_motor
            # For now, we use the assumption that better residual prediction → better tracking
            performance_loss = nn.MSELoss()(v_actual_batch, v_cmd_batch)
            
            # Combined loss
            combined_loss = alpha * residual_loss + beta * performance_loss
            
            # Backward pass
            combined_loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(self.models[rid].parameters(), max_norm=1.0)
            self.optimizers[rid].step()
            
            total_residual_loss += residual_loss.item()
            total_performance_loss += performance_loss.item()
            total_combined_loss += combined_loss.item()
            self.training_steps[rid] += 1
        
        if n_batches > 0:
            avg_residual_loss = total_residual_loss / min(3, n_batches)
            avg_performance_loss = total_performance_loss / min(3, n_batches)
            avg_combined_loss = total_combined_loss / min(3, n_batches)
            self.get_logger().debug(
                f'Robot {rid}: Combined loss = {avg_combined_loss:.6f} '
                f'(α={alpha:.2f}×residual={avg_residual_loss:.6f} + '
                f'β={beta:.2f}×performance={avg_performance_loss:.6f}), '
                f'Buffer size = {len(self.performance_buffers[rid])}'
            )
    
    def _get_loss_weights(self, training_step):
        """Adaptive loss weights (alpha for residual, beta for tracking) based on time.

        Uses elapsed training time in seconds (wall clock) since the end of
        the startup delay. Schedule:
          - 0–~100s:   alpha=1.0, beta=0.1
          - ~100–200s: alpha=0.7, beta=0.3
          - >200s:     alpha=0.1, beta=1.0 (kept beyond 300s)
        """
        try:
            # Compute seconds since training actually started
            if getattr(self, 'start_time', None) is None:
                elapsed = 0.0
            else:
                elapsed = max(0.0, time.time() - self.start_time - getattr(self, 'startup_delay', 0.0))
        except Exception:
            elapsed = 0.0

        if elapsed < 100.0:
            return 1.0, 0.1
        elif elapsed < 200.0:
            return 0.7, 0.3
        else:
            # After ~200s (and through/after 300s), emphasize performance
            return 0.1, 1.0
    
    def apply_perl_correction(self, robot_id, cmd_speed):
        """Apply PERL correction using pure residual learning with integral correction
        
        Flow:
        1. Calculate baseline motor command using physical model
        2. NN predicts motor residual based on current conditions
        3. Calculate integral correction from V error using (dv/du)^(-1)
        4. Final motor command = baseline + NN_residual + integral_correction
        """
        try:
            self.models[robot_id].eval()
            
            # Prepare NN input (4 features including v_residual_norm)
            # Calculate v_residual_norm based on recent actual vs commanded speed
            v_actual = self.latest_actual_speed[robot_id]
            v_residual = v_actual - cmd_speed
            v_residual_norm = v_residual / 0.15  # Normalize residual
            
            speed_diff_norm = self.latest_speed_diff[robot_id] / 0.6
            battery_norm = (self.latest_battery[robot_id] - 2.75) / 2.75
            cmd_speed_norm = cmd_speed / 1.0
            
            X = torch.FloatTensor([[v_residual_norm, speed_diff_norm, battery_norm, cmd_speed_norm]])
            
            # Physical model baseline
            u_physical = self.map_A * cmd_speed + self.map_B
            
            # NN predicts motor residual: how much to correct physical model
            with torch.no_grad():
                motor_residual = self.models[robot_id](X).item()
            
            # INTEGRAL CORRECTOR: Update and apply
            u_integral_correction = 0.0
            if self.use_integral_corrector:
                # Calculate V error (negative because we want to reduce error)
                v_error = cmd_speed - v_actual
                
                # Only integrate significant errors to avoid noise accumulation
                if abs(v_error) > self.min_v_error_for_integral:
                    # Update integral with decay to prevent excessive accumulation
                    self.v_error_integral[robot_id] = self.v_error_integral[robot_id] * self.integral_decay + v_error * 0.1  # dt=0.1s
                    
                    # Anti-windup: clamp integral
                    self.v_error_integral[robot_id] = np.clip(
                        self.v_error_integral[robot_id], 
                        -self.integral_max, 
                        self.integral_max
                    )
                else:
                    # Slow decay when error is small
                    self.v_error_integral[robot_id] *= 0.99
                
                # Reset integral on sign change (zero-crossing)
                if hasattr(self, 'prev_v_error') and robot_id in self.prev_v_error:
                    if self.prev_v_error[robot_id] * v_error < 0:  # Sign changed
                        self.v_error_integral[robot_id] *= 0.5  # Soft reset
                
                # Store previous error for next iteration
                if not hasattr(self, 'prev_v_error'):
                    self.prev_v_error = {}
                self.prev_v_error[robot_id] = v_error
                
                # Convert V error integral to U correction using (dv/du)^(-1)
                battery = self.latest_battery[robot_id]
                raw_slope = self.local_models[robot_id].get_slope(cmd_speed, battery)
                mapped_slope = self.map_dv_du_to_target_range(raw_slope)
                final_slope = mapped_slope + self.dv_du_robot_offsets[robot_id]
                
                if final_slope > 1e-6:
                    # u_correction = (dv/du)^(-1) * Ki * integral(v_error)
                    u_integral_correction = self.Ki[robot_id] * self.v_error_integral[robot_id] / final_slope
                else:
                    # Fallback: use nominal gain
                    u_integral_correction = self.Ki[robot_id] * self.v_error_integral[robot_id] * self.map_A
            
            # Store prediction for continuous learning
            if not hasattr(self, 'latest_predicted_residual'):
                self.latest_predicted_residual = {}
            self.latest_predicted_residual[robot_id] = motor_residual
            
            # Publish predicted residual for monitoring (now includes integral term)
            total_correction = motor_residual + u_integral_correction
            self.v_residual_pubs[robot_id].publish(Float64(data=total_correction))
            
            # Publish integral correction components for monitoring
            self.integral_correction_pubs[robot_id].publish(Float64(data=u_integral_correction))
            self.v_error_integral_pubs[robot_id].publish(Float64(data=self.v_error_integral[robot_id]))
            
            # During correction, also publish what the current target would be
            # This helps compare NN prediction vs what the target would be now
            battery = self.latest_battery[robot_id]
            v_actual = self.latest_actual_speed[robot_id]
            raw_slope_for_target = self.local_models[robot_id].get_slope(v_actual, battery)
            mapped_slope_for_target = self.map_dv_du_to_target_range(raw_slope_for_target)
            
            # Add robot-specific offset
            final_slope_for_target = mapped_slope_for_target + self.dv_du_robot_offsets[robot_id]
            
            if final_slope_for_target > 1e-6:
                u_ideal_now = cmd_speed / final_slope_for_target
            else:
                u_ideal_now = u_physical
            target_residual_now = u_ideal_now - u_physical
            
            # Publish current target values for comparison
            self.target_residual_pubs[robot_id].publish(Float64(data=target_residual_now))
            self.u_ideal_pubs[robot_id].publish(Float64(data=u_ideal_now))
            self.u_sent_pubs[robot_id].publish(Float64(data=u_physical))  # What physical model would send
            
            # Final motor command = physical model + NN residual + integral correction
            u_motor = u_physical + motor_residual + u_integral_correction
            
            # Clip motor command for safety
            u_motor = np.clip(u_motor, 0, 999)
            
            # Track motor commands for next dv/du update
            self.latest_u_sent[robot_id] = u_motor
            self.curr_u_for_slope[robot_id] = u_motor
            
            # Calculate speed command from motor command using du/dv
            battery = self.latest_battery[robot_id]
            raw_slope = self.local_models[robot_id].get_slope(cmd_speed, battery)
            mapped_slope = self.map_dv_du_to_target_range(raw_slope)
            
            # Add robot-specific offset
            final_slope = mapped_slope + self.dv_du_robot_offsets[robot_id]
            
            if final_slope > 1e-6:
                # Convert motor command back to expected speed: v = u * (dv/du)
                speed_from_motor = u_motor * final_slope
                speed_from_motor = np.clip(speed_from_motor, 0.0, 1.0)
            else:
                # Fallback: use physical model inverse
                speed_from_motor = (u_motor - self.map_B) / self.map_A
                speed_from_motor = np.clip(speed_from_motor, 0.0, 1.0)
            
            # Generate motor command string with consistent speed
            cmd_format = self.robot_cmd_format[robot_id]
            speed_int = int(speed_from_motor * 1000)  # Speed that matches motor command
            motor_cmd_str = f"{cmd_format['prefix']}{int(u_motor):03d}{speed_int:03d}{cmd_format['suffix']}"
            
            # Publish motor command string
            self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))
            
            # Publish the ACTUAL speed command being sent (not original MPC command)
            corrected_msg = Twist()
            corrected_msg.linear.x = speed_from_motor  # Actual speed in motor command string
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)
            
            # Log significant motor corrections
            if abs(total_correction) > 5.0:  # Significant motor correction
                battery = self.latest_battery[robot_id]
                self.get_logger().info(
                    f'PERL+I R{robot_id}: cmd={cmd_speed:.3f}, u_phys={u_physical:.1f}, '
                    f'NN_res={motor_residual:+.1f}, I_corr={u_integral_correction:+.1f}, '
                    f'u_motor={u_motor:.1f}, v_err_int={self.v_error_integral[robot_id]:.3f}, '
                    f'battery={battery:.2f}V [RESIDUAL+INTEGRAL]'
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
        # Initialize MPC-synchronized sampling with 1.0s intervals
        self.mpc_cycle_count = {1: 0, 2: 0, 3: 0}
        self.prev_u_mpc = {
            1: self.latest_u_sent[1],
            2: self.latest_u_sent[2],
            3: self.latest_u_sent[3]
        }
        self.prev_v_mpc = {
            1: self.latest_actual_speed[1],
            2: self.latest_actual_speed[2],
            3: self.latest_actual_speed[3]
        }
        self.prev_u_mpc_10cycles = {
            1: self.latest_u_sent[1],
            2: self.latest_u_sent[2],
            3: self.latest_u_sent[3]
        }
        self.prev_v_mpc_10cycles = {
            1: self.latest_actual_speed[1],
            2: self.latest_actual_speed[2],
            3: self.latest_actual_speed[3]
        }
        self.get_logger().info('Started PERL data collection with 1.0s MPC-SYNCHRONIZED dv/du sampling + Speed Synchronization')
        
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
            
            # Activate correction with continuous learning
            self.correction_active = True
            if self.continuous_learning:
                # Keep learning active for continuous improvement
                self.learning_active = True
                self.get_logger().info('Initial training complete - switching to continuous performance-based learning!')
            else:
                self.learning_active = False
                self.get_logger().info('Pure residual learning complete - correction active with u_physical + NN_residual!')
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
        
        # Update global dv/du range after loading all models
        self.update_global_dv_du_range()
    
    def publish_status(self):
        """Publish learning status"""
        status_msg = String()
        
        if not self.system_active:
            status_msg.data = "inactive"
        elif self.learning_active:
            elapsed = time.time() - self.start_time - self.startup_delay
            status_msg.data = f"learning ({elapsed:.0f}/{self.training_duration}s)"
        elif self.correction_active:
            if self.learning_active:
                status_msg.data = "correcting + continuous learning (PERL active)"
            else:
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
