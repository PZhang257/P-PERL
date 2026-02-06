#!/usr/bin/env python3
"""
Data Logger Node  –  timestamp‑matched + speed‑gate  (22 Jun 2025)

Only changes vs. your origin:
  • store cmd timestamps
  • merge_asof() for time alignment
  • gate: if |speed| < threshold, set command NaN then ffill()

Everything else (topics, parameters, log directory) is identical.
"""

import os
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool, String
from geometry_msgs.msg import Twist
import pandas as pd
import numpy as np
from datetime import datetime

class DataLoggerNode(Node):
    def __init__(self):
        super().__init__('data_logger')

        # ── parameters identical to original ────────────────────
        self.logging_active = False
        self.buffers = {
            rid: {
                'speed_ts': [], 'speed': [],
                'pos': [], 'cmd_ts': [], 'cmd': [],
                'corrected_cmd_ts': [], 'corrected_cmd': [],
                'sent_cmd_ts': [], 'sent_cmd': [],
                'battery_ts': [], 'battery': [],
                'du_hat_ts': [], 'du_hat': [],
                'dv_du_ts': [], 'dv_du': [],
                'dv_du_hat_ts': [], 'dv_du_hat': [],
                'dv_du_delta_ts': [], 'dv_du_delta': [],
                'du_dv_ts': [], 'du_dv': [],
                'motor_residual_ts': [], 'motor_residual': [],
                'target_residual_ts': [], 'target_residual': [],
                'u_ideal_ts': [], 'u_ideal': [],
                'u_sent_ts': [], 'u_sent': [],
                'int_corr_ts': [], 'int_corr': [],
                'v_err_int_ts': [], 'v_err_int': [],
                # New diagnostics
                'u_e2e_ts': [], 'u_e2e': [],
                'u_e2e_raw_ts': [], 'u_e2e_raw': [],
                'u_phys_ts': [], 'u_phys': [],
                'v_physical_ts': [], 'v_physical': [],
                'v_pred_nn_ts': [], 'v_pred_nn': [],
                # E2E inversion status
                'e2e_fb_ts': [], 'e2e_used_fb': [],
                'e2e_loss0_ts': [], 'e2e_loss0': [],
                'e2e_lossf_ts': [], 'e2e_lossf': [],
                'e2e_impr_ts': [], 'e2e_improvement': [],
            }
            for rid in (1, 2, 3)
        }
        self.data_dir = os.path.expanduser(
            '~/PERL/src/multi_robot_controller/data/logs')
        os.makedirs(self.data_dir, exist_ok=True)
        self.experiment_id = datetime.now().strftime('%Y%m%d_%H%M%S')

        # speed threshold (m/s) under which we consider the robot “still stopped”
        self.speed_threshold = 0.02          # tweak if needed

        # ── coordinator start / stop ────────────────────────────
        self.create_subscription(Bool,
                                 '/system/start_logging',
                                 self._start_cb, 10)

        # ── per‑robot topics ───────────────────────────────────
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
            self.create_subscription(String,
                                      f'/robot_{rid}/sent_command',
                                      lambda m, r=rid: self._sent_cmd_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/battery_voltage',
                                      lambda m, r=rid: self._battery_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/du_hat',
                                      lambda m, r=rid: self._du_hat_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/dv_du_slope',
                                      lambda m, r=rid: self._dv_du_cb(m, r), 10)
            # Learned slope diagnostics (three-head node)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/dv_du_hat',
                                      lambda m, r=rid: self._dv_du_hat_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/dv_du_delta',
                                      lambda m, r=rid: self._dv_du_delta_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/du_dv_slope',
                                      lambda m, r=rid: self._du_dv_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/v_residual_predicted',
                                      lambda m, r=rid: self._motor_residual_cb(m, r), 10)
            # Integral correction and state
            self.create_subscription(Float64,
                                      f'/robot_{rid}/integral_correction',
                                      lambda m, r=rid: self._int_corr_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/v_error_integral',
                                      lambda m, r=rid: self._v_err_int_cb(m, r), 10)
            # New subscriptions for training data
            self.create_subscription(Float64,
                                      f'/robot_{rid}/target_residual',
                                      lambda m, r=rid: self._target_residual_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/u_ideal',
                                      lambda m, r=rid: self._u_ideal_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/u_sent',
                                      lambda m, r=rid: self._u_sent_cb(m, r), 10)
            # E2E diagnostics
            self.create_subscription(Float64,
                                      f'/robot_{rid}/u_e2e',
                                      lambda m, r=rid: self._u_e2e_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/u_e2e_raw',
                                      lambda m, r=rid: self._u_e2e_raw_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/u_phys_baseline',
                                      lambda m, r=rid: self._u_phys_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/v_physical',
                                      lambda m, r=rid: self._v_physical_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/v_pred_nn',
                                      lambda m, r=rid: self._v_pred_nn_cb(m, r), 10)
            # E2E fallback status
            self.create_subscription(Bool,
                                      f'/robot_{rid}/e2e_used_fallback',
                                      lambda m, r=rid: self._e2e_fb_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/e2e_loss0',
                                      lambda m, r=rid: self._e2e_loss0_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/e2e_lossf',
                                      lambda m, r=rid: self._e2e_lossf_cb(m, r), 10)
            self.create_subscription(Float64,
                                      f'/robot_{rid}/e2e_improvement',
                                      lambda m, r=rid: self._e2e_impr_cb(m, r), 10)
            # raw json if you still publish it
            self.create_subscription(String,
                                      f'/robot_{rid}/raw_data',
                                      lambda m, r=rid: None, 10)

        # periodic safety save
        self.create_timer(10.0, self._periodic_save)

        self.get_logger().info('Data logger initialised – waiting for start')

    # ─────────────────────────────────────────────────────────────
    # helpers
    def _now(self):
        t = self.get_clock().now().to_msg()
        return t.sec + t.nanosec * 1e-9

    # ─────────────────────────────────────────────────────────────
    # callbacks
    def _start_cb(self, msg: Bool):
        if msg.data and not self.logging_active:
            self.logging_active = True
            self.experiment_id = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.get_logger().info('📊 logging STARTED')
        elif not msg.data and self.logging_active:
            self.logging_active = False
            self._save_all()
            self.get_logger().info('📊 logging STOPPED – files saved')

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

    def _sent_cmd_cb(self, msg: String, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['sent_cmd_ts'].append(self._now())
            b['sent_cmd'].append(msg.data)

    # E2E diagnostics callbacks
    def _u_e2e_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['u_e2e_ts'].append(self._now())
            b['u_e2e'].append(msg.data)

    def _u_e2e_raw_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['u_e2e_raw_ts'].append(self._now())
            b['u_e2e_raw'].append(msg.data)

    def _u_phys_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['u_phys_ts'].append(self._now())
            b['u_phys'].append(msg.data)

    def _v_physical_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['v_physical_ts'].append(self._now())
            b['v_physical'].append(msg.data)

    def _v_pred_nn_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['v_pred_nn_ts'].append(self._now())
            b['v_pred_nn'].append(msg.data)

    # E2E fallback callbacks
    def _e2e_fb_cb(self, msg: Bool, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['e2e_fb_ts'].append(self._now())
            b['e2e_used_fb'].append(1 if msg.data else 0)

    def _e2e_loss0_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['e2e_loss0_ts'].append(self._now())
            b['e2e_loss0'].append(msg.data)

    def _e2e_lossf_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['e2e_lossf_ts'].append(self._now())
            b['e2e_lossf'].append(msg.data)

    def _e2e_impr_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['e2e_impr_ts'].append(self._now())
            b['e2e_improvement'].append(msg.data)
    
    def _battery_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['battery_ts'].append(self._now())
            b['battery'].append(msg.data)
    
    def _du_hat_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['du_hat_ts'].append(self._now())
            b['du_hat'].append(msg.data)

    def _dv_du_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['dv_du_ts'].append(self._now())
            b['dv_du'].append(msg.data)

    def _du_dv_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['du_dv_ts'].append(self._now())
            b['du_dv'].append(msg.data)

    def _dv_du_hat_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['dv_du_hat_ts'].append(self._now())
            b['dv_du_hat'].append(msg.data)

    def _dv_du_delta_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['dv_du_delta_ts'].append(self._now())
            b['dv_du_delta'].append(msg.data)

    def _motor_residual_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['motor_residual_ts'].append(self._now())
            b['motor_residual'].append(msg.data)

    def _int_corr_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['int_corr_ts'].append(self._now())
            b['int_corr'].append(msg.data)

    def _v_err_int_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['v_err_int_ts'].append(self._now())
            b['v_err_int'].append(msg.data)
    
    def _target_residual_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['target_residual_ts'].append(self._now())
            b['target_residual'].append(msg.data)
    
    def _u_ideal_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['u_ideal_ts'].append(self._now())
            b['u_ideal'].append(msg.data)
    
    def _u_sent_cb(self, msg: Float64, rid: int):
        if self.logging_active:
            b = self.buffers[rid]
            b['u_sent_ts'].append(self._now())
            b['u_sent'].append(msg.data)

    # ─────────────────────────────────────────────────────────────
    # periodic & final save
    def _periodic_save(self):
        if self.logging_active:
            try:
                self._save_all()
                self.get_logger().info('💾 periodic save ok')
            except Exception as e:
                self.get_logger().error(f'💾 save failed: {e}')

    def _save_all(self):
        for rid, b in self.buffers.items():
            if not b['speed_ts']:
                continue

            # --- build dfs ---
            spd_df = pd.DataFrame({
                't': b['speed_ts'],
                'speed': b['speed'],
                'position': b['pos'] +
                            [np.nan]*(len(b['speed_ts']) - len(b['pos']))
            }).sort_values('t')

            cmd_df = pd.DataFrame({
                't': b['cmd_ts'],
                'command': b['cmd']
            }).sort_values('t')

            corrected_cmd_df = pd.DataFrame({
                't': b['corrected_cmd_ts'],
                'corrected_command': b['corrected_cmd']
            }).sort_values('t')

            sent_cmd_df = pd.DataFrame({
                't': b['sent_cmd_ts'],
                'sent_command': b['sent_cmd']
            }).sort_values('t')

            battery_df = pd.DataFrame({
                't': b['battery_ts'],
                'battery_voltage': b['battery']
            }).sort_values('t')

            du_hat_df = pd.DataFrame({
                't': b['du_hat_ts'],
                'du_hat': b['du_hat']
            }).sort_values('t')

            dv_du_df = pd.DataFrame({
                't': b['dv_du_ts'],
                'dv_du': b['dv_du']
            }).sort_values('t')

            dv_du_hat_df = pd.DataFrame({
                't': b['dv_du_hat_ts'],
                'dv_du_hat': b['dv_du_hat']
            }).sort_values('t')

            dv_du_delta_df = pd.DataFrame({
                't': b['dv_du_delta_ts'],
                'dv_du_delta': b['dv_du_delta']
            }).sort_values('t')

            du_dv_df = pd.DataFrame({
                't': b['du_dv_ts'],
                'du_dv': b['du_dv']
            }).sort_values('t')

            motor_residual_df = pd.DataFrame({
                't': b['motor_residual_ts'],
                'motor_residual': b['motor_residual']
            }).sort_values('t')
            
            target_residual_df = pd.DataFrame({
                't': b['target_residual_ts'],
                'target_residual': b['target_residual']
            }).sort_values('t')
            
            u_ideal_df = pd.DataFrame({
                't': b['u_ideal_ts'],
                'u_ideal': b['u_ideal']
            }).sort_values('t')
            
            u_sent_df = pd.DataFrame({
                't': b['u_sent_ts'],
                'u_sent_physical': b['u_sent']
            }).sort_values('t')

            # New E2E diagnostics
            u_e2e_df = pd.DataFrame({
                't': b['u_e2e_ts'],
                'u_e2e': b['u_e2e']
            }).sort_values('t')
            u_e2e_raw_df = pd.DataFrame({
                't': b['u_e2e_raw_ts'],
                'u_e2e_raw': b['u_e2e_raw']
            }).sort_values('t')
            u_phys_df = pd.DataFrame({
                't': b['u_phys_ts'],
                'u_phys_baseline': b['u_phys']
            }).sort_values('t')
            v_physical_df = pd.DataFrame({
                't': b['v_physical_ts'],
                'v_physical': b['v_physical']
            }).sort_values('t')
            v_pred_nn_df = pd.DataFrame({
                't': b['v_pred_nn_ts'],
                'v_pred_nn': b['v_pred_nn']
            }).sort_values('t')
            # E2E fallback status
            e2e_fb_df = pd.DataFrame({
                't': b['e2e_fb_ts'],
                'e2e_used_fallback': b['e2e_used_fb']
            }).sort_values('t')
            e2e_loss0_df = pd.DataFrame({
                't': b['e2e_loss0_ts'],
                'e2e_loss0': b['e2e_loss0']
            }).sort_values('t')
            e2e_lossf_df = pd.DataFrame({
                't': b['e2e_lossf_ts'],
                'e2e_lossf': b['e2e_lossf']
            }).sort_values('t')
            e2e_impr_df = pd.DataFrame({
                't': b['e2e_impr_ts'],
                'e2e_improvement': b['e2e_improvement']
            }).sort_values('t')

            int_corr_df = pd.DataFrame({
                't': b['int_corr_ts'],
                'integral_correction': b['int_corr']
            }).sort_values('t')

            v_err_int_df = pd.DataFrame({
                't': b['v_err_int_ts'],
                'v_error_integral': b['v_err_int']
            }).sort_values('t')

            # --- timestamp merge: latest cmd ≤ speed row ---
            merged = pd.merge_asof(spd_df, cmd_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, corrected_cmd_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, sent_cmd_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, battery_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, du_hat_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, dv_du_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, dv_du_hat_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, dv_du_delta_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, du_dv_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, motor_residual_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, target_residual_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, u_ideal_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, u_sent_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, u_e2e_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, u_e2e_raw_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, u_phys_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, v_physical_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, v_pred_nn_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, e2e_fb_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, e2e_loss0_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, e2e_lossf_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, e2e_impr_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, int_corr_df,
                                   on='t', direction='backward')
            merged = pd.merge_asof(merged, v_err_int_df,
                                   on='t', direction='backward')

            # --- gate: until robot really moves, blank the command ---
            stopped = merged['speed'].abs() < self.speed_threshold
            merged.loc[stopped, 'command'] = np.nan
            merged.loc[stopped, 'corrected_command'] = np.nan
            merged.loc[stopped, 'sent_command'] = np.nan
            merged.loc[stopped, 'du_hat'] = np.nan
            merged.loc[stopped, 'dv_du'] = np.nan
            merged.loc[stopped, 'dv_du_hat'] = np.nan
            merged.loc[stopped, 'dv_du_delta'] = np.nan
            merged.loc[stopped, 'du_dv'] = np.nan
            merged.loc[stopped, 'motor_residual'] = np.nan
            merged.loc[stopped, 'target_residual'] = np.nan
            merged.loc[stopped, 'u_ideal'] = np.nan
            merged.loc[stopped, 'u_sent_physical'] = np.nan
            merged.loc[stopped, 'integral_correction'] = np.nan
            merged.loc[stopped, 'v_error_integral'] = np.nan

            cols_to_ffill = [
                'command', 'corrected_command', 'sent_command',
                'du_hat', 'dv_du', 'dv_du_hat', 'dv_du_delta', 'du_dv',
                'motor_residual', 'target_residual', 'u_ideal',
                'u_sent_physical', 'integral_correction', 'v_error_integral',
                'battery_voltage',
                # New
                'u_e2e', 'u_e2e_raw', 'u_phys_baseline', 'v_physical', 'v_pred_nn',
                'e2e_used_fallback', 'e2e_loss0', 'e2e_lossf', 'e2e_improvement'
            ]
            existing_cols = [c for c in cols_to_ffill if c in merged.columns]
            merged.loc[:, existing_cols] = merged[existing_cols].ffill()

            # --- save ---
            fn = os.path.join(self.data_dir,
                              f'robot_{rid}_data_{self.experiment_id}.csv')
            merged.to_csv(fn, index=False)
            self.get_logger().info(f'Saved {len(merged)} rows → {fn}')

    # ─────────────────────────────────────────────────────────────
    # shutdown
    def _shutdown(self):
        if self.logging_active:
            self._save_all()
        self.get_logger().info('📊 logger shutdown complete')

# ─────────────────────────────────────────────────────────────────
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

