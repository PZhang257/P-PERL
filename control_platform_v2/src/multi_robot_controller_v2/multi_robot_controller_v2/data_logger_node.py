#!/usr/bin/env python3
"""
Data Logger Node – Enhanced for Pure NN with Local Linearization
Captures Pure NN motor commands, dv/du slopes, and phase transitions.
"""

import os
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool, String
from geometry_msgs.msg import Twist
import pandas as pd
import numpy as np
from datetime import datetime
import json

class DataLoggerNode(Node):
    def __init__(self):
        super().__init__('data_logger')

        # Parameters
        self.logging_active = False
        self.buffers = {
            rid: {'speed_ts': [], 'speed': [],
                  'pos': [], 'cmd_ts': [], 'cmd': [], 
                  'corrected_cmd_ts': [], 'corrected_cmd': [],
                  'motor_cmd_ts': [], 'motor_cmd': [],  # Pure NN motor commands
                  'sent_cmd_ts': [], 'sent_cmd': [],
                  'du_hat_ts': [], 'du_hat': [],
                  'dv_du_ts': [], 'dv_du': [],  # Local linearization slopes
                  'raw_data_ts': [], 'battery': [], 'speed_diff': []}  # Battery and wheel speed diff
            for rid in (1, 2, 3)
        }
        
        # Phase tracking for Pure NN
        self.phase_transitions = []
        self.current_phase = "inactive"
        
        self.data_dir = os.path.expanduser(
            '~/PERL/control_platform_v2/src/multi_robot_controller_v2/data/logs')
        os.makedirs(self.data_dir, exist_ok=True)
        self.experiment_id = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Speed threshold (m/s) under which we consider the robot "still stopped"
        self.speed_threshold = 0.02

        # Coordinator start/stop
        self.create_subscription(Bool,
                                 '/system/start_logging',
                                 self._start_cb, 10)

        # Load motor mapping parameters
        self.load_motor_mapping()
        
        # Subscribe to Pure NN and PERL learning status
        self.create_subscription(String, '/learning/status', self.learning_status_cb, 10)
        
        # Per-robot topics
        for rid in (1, 2, 3):
            self.create_subscription(Float64,
                                      f'/robot_{rid}/actual_speed',
                                      lambda m, r=rid: self._spd_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/position',
                                      lambda m, r=rid: self._pos_cb(m, r), 10)
            self.create_subscription(Twist,
                                      f'/robot_{rid}/cmd_vel',
                                      lambda m, r=rid: self._cmd_cb(m, r), 10)
            self.create_subscription(Twist,
                                      f'/robot_{rid}/corrected_cmd_vel',
                                      lambda m, r=rid: self._corrected_cmd_cb(m, r), 10)
            
            # Pure NN motor commands (Float64, not String)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/motor_command',
                                      lambda m, r=rid: self._motor_cmd_cb(m, r), 10)
            
            # Sent command tracking
            self.create_subscription(Float64,
                                      f'/robot_{rid}/sent_command',
                                      lambda m, r=rid: self._sent_cmd_cb(m, r), 10)
            
            # PERL delta_u predictions
            self.create_subscription(Float64,
                                      f'/robot_{rid}/du_hat',
                                      lambda m, r=rid: self._du_hat_cb(m, r), 10)
            
            # Raw data for battery and wheel speed difference
            self.create_subscription(String,
                                      f'/robot_{rid}/raw_data',
                                      lambda m, r=rid: self._raw_data_cb(m, r), 10)
            
            # dv/du slope estimates (new topic for local linearization)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/dv_du_slope',
                                      lambda m, r=rid: self._dv_du_cb(m, r), 10)

        # Periodic safety save
        self.create_timer(10.0, self._periodic_save)

        self.get_logger().info('Enhanced Data Logger initialized – ready for Pure NN and PERL')
    
    def load_motor_mapping(self):
        """Load motor mapping parameters from config"""
        try:
            import yaml
            config_path = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/config/robot_params.yaml')
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            motor_config = config.get('motor_mapping', {})
            self.map_A = float(motor_config.get('A', 999.0))
            self.map_B = float(motor_config.get('B', 0.0))
            self.get_logger().info(f'Loaded motor mapping: A={self.map_A}, B={self.map_B}')
        except Exception as e:
            self.get_logger().warn(f'Failed to load motor mapping, using defaults: {e}')
            self.map_A = 999.0
            self.map_B = 0.0

    def _now(self):
        t = self.get_clock().now().to_msg()
        return t.sec + t.nanosec * 1e-9

    # Callbacks
    def _start_cb(self, msg: Bool):
        if msg.data and not self.logging_active:
            self.logging_active = True
            self.experiment_id = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.phase_transitions.append({
                'timestamp': self._now(),
                'phase': 'logging_started'
            })
            self.get_logger().info('📊 Enhanced logging STARTED - capturing Pure NN and dv/du data')
        elif not msg.data and self.logging_active:
            self.logging_active = False
            self.phase_transitions.append({
                'timestamp': self._now(),
                'phase': 'logging_stopped'
            })
            self._save_all()
            self.get_logger().info('📊 Enhanced logging STOPPED – files saved')

    def learning_status_cb(self, msg: String):
        """Track Pure NN and PERL phase transitions"""
        new_phase = msg.data
        if new_phase != self.current_phase:
            self.phase_transitions.append({
                'timestamp': self._now(),
                'phase': new_phase
            })
            self.current_phase = new_phase
            if self.logging_active:
                self.get_logger().info(f'📈 Phase transition: {new_phase}')

    def _spd_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['speed_ts'].append(self._now())
            b['speed'].append(msg.data)

    def _pos_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            self.buffers[rid]['pos'].append(msg.data)

    def _cmd_cb(self, msg: Twist, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['cmd_ts'].append(self._now())
            b['cmd'].append(msg.linear.x)

    def _corrected_cmd_cb(self, msg: Twist, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['corrected_cmd_ts'].append(self._now())
            b['corrected_cmd'].append(msg.linear.x)
    
    def _motor_cmd_cb(self, msg: Float64, rid: int):
        """Handle Pure NN motor commands (Float64)"""
        if self.logging_active:
            b = self.buffers[rid]
            b['motor_cmd_ts'].append(self._now())
            b['motor_cmd'].append(msg.data)
            
            # Log first motor command reception
            if not hasattr(self, '_motor_cmd_first_logged'):
                self._motor_cmd_first_logged = {1: False, 2: False, 3: False}
            if not self._motor_cmd_first_logged[rid]:
                # Convert to velocity for logging
                velocity = (msg.data - self.map_B) / self.map_A
                self.get_logger().info(f'📝 Pure NN Robot {rid}: First motor command logged (u={msg.data:.0f} -> v={velocity:.3f} m/s)')
                self._motor_cmd_first_logged[rid] = True

    def _sent_cmd_cb(self, msg: Float64, rid: int):
        """Handle sent motor commands"""
        if self.logging_active:
            b = self.buffers[rid]
            b['sent_cmd_ts'].append(self._now())
            b['sent_cmd'].append(msg.data)
    
    def _du_hat_cb(self, msg: Float64, rid: int):
        """Handle PERL delta_u predictions"""
        if self.logging_active:
            b = self.buffers[rid]
            b['du_hat_ts'].append(self._now())
            b['du_hat'].append(msg.data)
    
    def _dv_du_cb(self, msg: Float64, rid: int):
        """Handle local linearization dv/du slopes"""
        if self.logging_active:
            b = self.buffers[rid]
            b['dv_du_ts'].append(self._now())
            b['dv_du'].append(msg.data)
    
    def _raw_data_cb(self, msg: String, rid: int):
        """Parse raw data for battery and wheel speed difference"""
        if not self.logging_active:
            return
            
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
                    expected_id = 4 if rid == 3 else rid
                    
                    if data_robot_id == expected_id:
                        battery = float(parts[3])
                        speed_diff = float(parts[4])
                        
                        b = self.buffers[rid]
                        b['raw_data_ts'].append(self._now())
                        b['battery'].append(battery)
                        b['speed_diff'].append(speed_diff)
                        
        except Exception as e:
            self.get_logger().debug(f'Error parsing raw data for robot {rid}: {e}')

    def _periodic_save(self):
        if self.logging_active:
            try:
                self._save_all()
            except Exception as e:
                self.get_logger().error(f'💾 Periodic save failed: {e}')

    def _save_all(self):
        """Save all collected data with enhanced Pure NN columns"""
        for rid, b in self.buffers.items():
            if not b['speed_ts']:
                continue

            # Build individual DataFrames
            spd_df = pd.DataFrame({
                't': b['speed_ts'],
                'speed': b['speed'],
                'position': b['pos'] + [np.nan] * (len(b['speed_ts']) - len(b['pos']))
            }).sort_values('t')

            cmd_df = pd.DataFrame({
                't': b['cmd_ts'],
                'command': b['cmd']
            }).sort_values('t')

            corrected_cmd_df = pd.DataFrame({
                't': b['corrected_cmd_ts'],
                'corrected_command': b['corrected_cmd']
            }).sort_values('t')

            # Pure NN motor commands
            motor_cmd_df = pd.DataFrame({
                't': b['motor_cmd_ts'],
                'motor_command': b['motor_cmd']
            }).sort_values('t') if b['motor_cmd_ts'] else pd.DataFrame({'t': [], 'motor_command': []})

            sent_cmd_df = pd.DataFrame({
                't': b['sent_cmd_ts'],
                'sent_command': b['sent_cmd']
            }).sort_values('t') if b['sent_cmd_ts'] else pd.DataFrame({'t': [], 'sent_command': []})

            du_hat_df = pd.DataFrame({
                't': b['du_hat_ts'],
                'du_hat': b['du_hat']
            }).sort_values('t') if b['du_hat_ts'] else pd.DataFrame({'t': [], 'du_hat': []})
            
            # Local linearization dv/du slopes
            dv_du_df = pd.DataFrame({
                't': b['dv_du_ts'],
                'dv_du_slope': b['dv_du']
            }).sort_values('t') if b['dv_du_ts'] else pd.DataFrame({'t': [], 'dv_du_slope': []})
            
            # Raw data (battery, wheel speed difference)
            raw_data_df = pd.DataFrame({
                't': b['raw_data_ts'],
                'battery_voltage': b['battery'],
                'wheel_speed_diff': b['speed_diff']
            }).sort_values('t') if b['raw_data_ts'] else pd.DataFrame({'t': [], 'battery_voltage': [], 'wheel_speed_diff': []})

            # Timestamp merge: latest data ≤ speed row
            merged = pd.merge_asof(spd_df, cmd_df, on='t', direction='backward')
            merged = pd.merge_asof(merged, corrected_cmd_df, on='t', direction='backward')
            merged = pd.merge_asof(merged, motor_cmd_df, on='t', direction='backward')
            merged = pd.merge_asof(merged, sent_cmd_df, on='t', direction='backward')
            merged = pd.merge_asof(merged, du_hat_df, on='t', direction='backward')
            merged = pd.merge_asof(merged, dv_du_df, on='t', direction='backward')
            merged = pd.merge_asof(merged, raw_data_df, on='t', direction='backward')

            # Convert motor commands to velocities for analysis
            if 'motor_command' in merged.columns:
                merged['motor_command_velocity'] = (merged['motor_command'] - self.map_B) / self.map_A
            
            if 'sent_command' in merged.columns:
                merged['sent_command_velocity'] = (merged['sent_command'] - self.map_B) / self.map_A

            # Speed gating: blank commands when robot is stopped
            stopped = merged['speed'].abs() < self.speed_threshold
            merged.loc[stopped, 'command'] = np.nan
            merged.loc[stopped, 'sent_command'] = np.nan
            merged.loc[stopped, 'du_hat'] = np.nan
            
            # Forward fill commands
            merged['command'] = merged['command'].ffill()
            if 'corrected_command' in merged.columns:
                merged['corrected_command'] = merged['corrected_command'].ffill()
            if 'motor_command' in merged.columns:
                merged['motor_command'] = merged['motor_command'].ffill()
                merged['motor_command_velocity'] = merged['motor_command_velocity'].ffill()
            if 'sent_command' in merged.columns:
                merged['sent_command'] = merged['sent_command'].ffill()
                merged['sent_command_velocity'] = merged['sent_command_velocity'].ffill()
            if 'du_hat' in merged.columns:
                merged['du_hat'] = merged['du_hat'].ffill()
            if 'dv_du_slope' in merged.columns:
                merged['dv_du_slope'] = merged['dv_du_slope'].ffill()
            if 'battery_voltage' in merged.columns:
                merged['battery_voltage'] = merged['battery_voltage'].ffill()
            if 'wheel_speed_diff' in merged.columns:
                merged['wheel_speed_diff'] = merged['wheel_speed_diff'].ffill()

            # Save robot data
            fn = os.path.join(self.data_dir, f'robot_{rid}_data_{self.experiment_id}.csv')
            merged.to_csv(fn, index=False)
            
            # Count non-empty columns for logging
            non_empty_cols = []
            if merged['motor_command'].notna().any():
                non_empty_cols.append('motor_cmd')
            if merged['du_hat'].notna().any():
                non_empty_cols.append('du_hat')
            if merged['dv_du_slope'].notna().any():
                non_empty_cols.append('dv_du')
            if merged['battery_voltage'].notna().any():
                non_empty_cols.append('battery')
            if merged['wheel_speed_diff'].notna().any():
                non_empty_cols.append('wheel_diff')
                
            extra_info = f" [+{','.join(non_empty_cols)}]" if non_empty_cols else ""
            self.get_logger().info(f'💾 Robot {rid}: {len(merged)} rows → {os.path.basename(fn)}{extra_info}')

        # Save phase transitions
        if self.phase_transitions:
            phase_fn = os.path.join(self.data_dir, f'phase_transitions_{self.experiment_id}.json')
            with open(phase_fn, 'w') as f:
                json.dump(self.phase_transitions, f, indent=2)
            self.get_logger().info(f'💾 Phase transitions: {len(self.phase_transitions)} events → {os.path.basename(phase_fn)}')

    def _shutdown(self):
        if self.logging_active:
            self._save_all()
        self.get_logger().info('📊 Enhanced logger shutdown complete')

def main():
    rclpy.init()
    node = DataLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._shutdown()
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()