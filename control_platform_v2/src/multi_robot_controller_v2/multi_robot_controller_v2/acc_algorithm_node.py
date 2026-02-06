#!/usr/bin/env python3
"""
ACC (Adaptive Cruise Control) Algorithm Implementation
This implements your original Windows ACC logic as a plug-and-play algorithm
Modified to remove artificial gap and work with proper initial positions
"""
import rclpy
from multi_robot_controller_v2.control_algorithm_base import ControlAlgorithmBase
import pandas as pd
import numpy as np
import os

class ACCAlgorithm(ControlAlgorithmBase):
    """
    ACC Algorithm Implementation
    Implements leader-follower control with your original ACC logic
    """
    
    def setup_algorithm(self):
        """Initialize ACC-specific parameters and load trajectory data"""
        
        # ACC parameters - removed artificial desired_gap
        self.k_v = 1.0  # Velocity gain
        self.k_g = 1.0  # Gap gain
        self.T_d = 2.0  # Desired time headway (THIS determines following distance)
        self.stability_threshold = 1.5  # Headway change threshold
        
        # Note: Initial physical spacing of 0.95m is handled by robot_interface_node
        # through initial position offsets, not in the control algorithm
        
        # Load trajectory data for leader
        self.load_leader_trajectory()
        
        # Algorithm state
        self.current_step = 0
        self.trajectory_active = False
        self.previous_headways = {2: 0.0, 3: 0.0}  # Previous headway for each follower
        
        self.log_info("ACC Algorithm parameters initialized")
        self.log_info("Using time-based headway control (T_d = 2.0s)")
    
    def load_leader_trajectory(self):
        """Load leader trajectory from CSV files - same as original"""
        try:
            data_path = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/data/')
            experiment_file = os.path.join(data_path, 'Experiment_2.csv')
            rpm_file = os.path.join(data_path, 'interpolated_rpm_robot_7_95.csv')
            
            if not os.path.exists(experiment_file):
                self.log_info('CSV files not found - creating dummy trajectory')
                self.create_dummy_trajectory()
                return
            
            # Load experiment data - same as original
            experiment = pd.read_csv(experiment_file)
            self.speed_trajectory = experiment['PID_Test_9'].dropna().tolist()
            
            # Load RPM mapping - same as original
            real_speed = pd.read_csv(rpm_file)
            real_speed['Y'] = real_speed['Y'].round(decimals=3)
            real_speed['X'] = real_speed['X'].round(decimals=0)
            
            self.rpm_mapping = dict(zip(real_speed['Y'], real_speed['X']))
            self.speed_values = real_speed['Y'].tolist()
            
            self.log_info(f'Loaded trajectory with {len(self.speed_trajectory)} steps')
            
        except Exception as e:
            self.log_info(f'Failed to load trajectory: {e} - using dummy trajectory')
            self.create_dummy_trajectory()
    
    def create_dummy_trajectory(self):
        """Create dummy trajectory for testing"""
        accel_phase = np.linspace(0.1, 0.8, 20)  # 4 seconds acceleration
        cruise_phase = np.full(50, 0.8)          # 10 seconds cruise
        decel_phase = np.linspace(0.8, 0.1, 20)  # 4 seconds deceleration
        stop_phase = np.zeros(10)                # 2 seconds stop
        
        self.speed_trajectory = np.concatenate([
            accel_phase, cruise_phase, decel_phase, stop_phase
        ]).tolist()
        
        self.rpm_mapping = {speed: int(speed * 1000) for speed in np.arange(0, 1.0, 0.01)}
        self.speed_values = list(self.rpm_mapping.keys())
    
    def find_closest_speed(self, target_speed):
        """Find closest available speed value - same as original"""
        if not self.speed_values:
            return target_speed
        
        abs_diff = [abs(s - target_speed) for s in self.speed_values]
        min_idx = abs_diff.index(min(abs_diff))
        return self.speed_values[min_idx]
    
    def on_algorithm_start(self):
        """Called when ACC algorithm is activated"""
        self.trajectory_active = True
        self.current_step = 0
        self.log_info("Starting ACC trajectory execution")
    
    def on_algorithm_stop(self):
        """Called when ACC algorithm is deactivated"""
        self.trajectory_active = False
        self.log_info("ACC trajectory execution stopped")
    
    def compute_commands(self):
        """
        ═══════════════════════════════════════════════════════════════
        MAIN ACC ALGORITHM - USES PROCESSED DATA FROM ROBOT INTERFACES
        ═══════════════════════════════════════════════════════════════
        Returns: {robot_id: velocity_command}
        """
        commands = {}
        
        # Robot 1: Leader - follows predefined trajectory
        commands[1] = self.compute_leader_command()
        
        # Robot 2: Follows Robot 1
        commands[2] = self.compute_follower_command(follower_id=2, leader_id=1)
        
        # Robot 3: Follows Robot 2
        commands[3] = self.compute_follower_command(follower_id=3, leader_id=2)
        
        return commands
    
    def compute_leader_command(self):
        """Compute command for leader robot - same as original trajectory logic"""
        if not self.trajectory_active or self.current_step >= len(self.speed_trajectory):
            if self.trajectory_active:
                self.log_info("Leader trajectory completed")
                self.trajectory_active = False
            return 0.0
        
        # Get current speed from trajectory
        target_speed = self.speed_trajectory[self.current_step]
        closest_speed = self.find_closest_speed(target_speed)
        
        self.log_debug(f'Leader step {self.current_step}: Speed = {closest_speed:.3f} m/s')
        self.current_step += 1
        
        return closest_speed
    
    def compute_follower_command(self, follower_id, leader_id):
        """
        ═══════════════════════════════════════════════════════════════
        COMPUTE ACC COMMAND - USES PROCESSED DATA FROM BASE CLASS
        Now works with actual positions (including initial offsets)
        ═══════════════════════════════════════════════════════════════
        """
        # ============ GET PROCESSED ROBOT DATA ============
        follower_state = self.get_robot_state(follower_id)
        leader_state = self.get_robot_state(leader_id)
        
        follower_speed = follower_state['speed']      # From self.robot_speeds[follower_id]
        follower_position = follower_state['position'] # From self.robot_positions[follower_id]
        leader_speed = leader_state['speed']          # From self.robot_speeds[leader_id]
        leader_position = leader_state['position']    # From self.robot_positions[leader_id]
        
        # ============ CALCULATE CURRENT HEADWAY ============
        # Note: Positions now include initial offsets from robot_interface_node
        # Example at start: leader_pos=0, follower_pos=-0.95, headway=0.95m
        current_headway = leader_position - follower_position
        previous_headway = self.previous_headways[follower_id]
        
        # ============ SAFETY CHECK: FOLLOWER AHEAD OF LEADER ============
        if current_headway < 0:
            self.log_error(
                f"POSITION ERROR: Robot {follower_id} ahead of {leader_id} by {-current_headway:.3f}m! "
                f"Stopping robot."
            )
            self.previous_headways[follower_id] = current_headway
            return 0.0  # Emergency stop
        
        # ============ CHECK STABILITY CONDITION - SAME AS ORIGINAL ============
        headway_change = abs(current_headway - previous_headway)
        
        if headway_change <= self.stability_threshold:
            # ============ APPLY ACC CONTROL - CORRECTED VERSION ============
            new_speed = self.enhanced_linear_acc_controller(
                v_i_prev=follower_speed,
                v_ip1_prev=leader_speed,
                p_i_prev=follower_position,
                p_ip1_prev=leader_position,  # Use actual position, NO artificial offset!
                T_d=self.T_d,
                dt=0.1  # Control interval
            )
            
            # ============ APPLY SPEED LIMITS - MODIFIED LOGIC ============
            if 0 < new_speed < 0.07:
                # Instead of fixed 0.15, use proportional to leader speed
                command_speed = max(0.07, min(0.15, leader_speed * 0.5))
            elif 0.07 <= new_speed < 1.0:
                command_speed = new_speed
            elif new_speed >= 1.0:
                command_speed = 1.0  # Maximum speed limit
            else:
                command_speed = 0.0  # Stop if negative
        else:
            # Maintain current speed if headway changing rapidly - same as original
            command_speed = follower_speed
        
        # ============ STOP IF LEADER HAS STOPPED - SAME LOGIC AS ORIGINAL ============
        if leader_speed <= 0.01:
            command_speed = 0.0
        
        # Update previous headway
        self.previous_headways[follower_id] = current_headway
        
        self.log_debug(
            f'Robot {follower_id}: Headway={current_headway:.3f}m, '
            f'Speed={command_speed:.3f}m/s, Leader={leader_speed:.3f}m/s'
        )
        
        return command_speed
    
    def enhanced_linear_acc_controller(self, v_i_prev, v_ip1_prev, p_i_prev, p_ip1_prev, T_d, dt):
        """
        ═══════════════════════════════════════════════════════════════
        ENHANCED LINEAR ACC CONTROLLER - CORRECTED TO USE ONLY TIME HEADWAY
        ═══════════════════════════════════════════════════════════════
        """
        # Control law - same formula as original
        velocity_error = v_ip1_prev - v_i_prev
        
        # Gap error calculation - CORRECTED: Only use time-based headway
        actual_gap = p_ip1_prev - p_i_prev
        desired_following_distance = v_i_prev * T_d  # Only time headway!
        gap_error = actual_gap - desired_following_distance
        # Removed the artificial "- self.desired_gap" term
        
        # Control input - same formula as original
        u_i = self.k_v * velocity_error + self.k_g * gap_error
        
        # New velocity - same as original
        v_i_new = v_i_prev + u_i * dt
        
        return v_i_new

def main():
    rclpy.init()
    
    acc_algorithm = ACCAlgorithm("ACC")
    
    try:
        rclpy.spin(acc_algorithm)
    except KeyboardInterrupt:
        pass
    finally:
        acc_algorithm.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
