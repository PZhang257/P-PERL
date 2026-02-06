#!/usr/bin/env python3
"""
PERL Two-Head Residual Learning Node (MPC + dv/du + Residual + Adaptive Integral)

This node keeps your current PERL data flow and topics, but replaces the single-head
residual NN with two separate networks: one predicts the residual (u units) and the
other predicts the adaptive integral correction term (u units). Training uses a
performance-driven loss on U-space so the integral network learns commands with
meaningful magnitude while the residual network stays supervised on the residual target
(u_ideal - u_physical).

Existing functionality (topics, dv/du updates, logging) is preserved.
"""
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String, Bool
from geometry_msgs.msg import Twist

# Reuse dv/du model and base node helpers from the existing PERL node
from .residual_learning_node_motor_cmd import (
    LocalLinearizationModel,
    PERLNode,
)


class ResidualNN(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        z = self.relu(self.fc1(x))
        z = self.dropout(z)
        z = self.relu(self.fc2(z))
        z = self.dropout(z)
        return self.head(z)


class IntegralNN(nn.Module):
    def __init__(self, input_dim=5, hidden_dim=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        z = self.relu(self.fc1(x))
        z = self.dropout(z)
        z = self.relu(self.fc2(z))
        z = self.dropout(z)
        return self.head(z)


class PERLTwoHeadNode(PERLNode):
    """
    Extends the existing PERLNode with a two-head NN and modified training/inference.
    It keeps publishers/subscribers, dv/du logic, and logging topics unchanged.
    """

    def __init__(self):
        super().__init__()
        # Training phase duration for two-head node
        self.training_duration = 110.0

        # Override physical model mapping for dual-head control
        # Use u = 500 * v + B for baseline conversions in this node
        self.map_A = 500.0
        # Re-initialize local dv/du models with nominal slope 1/map_A
        self.local_models = {
            rid: LocalLinearizationModel(default_slope=1.0 / self.map_A)
            for rid in [1, 2, 3]
        }

        # Dual-network variant: residual and integral networks per robot
        self.models_res = {rid: ResidualNN(input_dim=5) for rid in [1, 2, 3]}
        self.models_ui = {rid: IntegralNN(input_dim=5) for rid in [1, 2, 3]}
        # Optimizers (higher LR for integral to ensure effect magnitude)
        self.learning_rate_ui = 0.005
        self.optimizers_res = {
            rid: optim.Adam(self.models_res[rid].parameters(), lr=self.learning_rate)
            for rid in [1, 2, 3]
        }
        self.optimizers_ui = {
            rid: optim.Adam(self.models_ui[rid].parameters(), lr=self.learning_rate_ui)
            for rid in [1, 2, 3]
        }

        # Adaptive integral by NN: keep explicit integral state only as an input feature
        # (we still maintain v_error_integral for features/diagnostics)
        self.use_explicit_integral_fb = False  # external I disabled in this node

        # Rate limits and clamps for safety
        self.ui_max = 60.0           # max absolute u_I contribution
        self.ui_delta_max = 5.0      # max change per cycle in u_I
        # Raise residual rate limit to allow faster adaptation while staying stable
        self.res_delta_max = 40.0    # max change per cycle in residual
        # Scale factor to amplify IntegralNN output before applying as motor units
        self.ui_scale = 100.0
        self.prev_ui = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_res = {1: 0.0, 2: 0.0, 3: 0.0}

        # Separate model dir to avoid mixing weights with single-head model
        self.model_dir = os.path.expanduser('~/PERL/models_two_head')
        os.makedirs(self.model_dir, exist_ok=True)

        # Try load two-head models if available (may restore dv/du grids)
        self.load_models()

        self.get_logger().info('PERL Two-Head node initialized (residual + adaptive I)')
        self.get_logger().info(f'[2H] Physical model override: u = {self.map_A} * v + {self.map_B}')

    # ------------------------ Inference path ------------------------ #
    def apply_perl_correction(self, robot_id, cmd_speed):
        """Apply correction using two-head NN: residual_hat (u) + u_I_hat (u)."""
        try:
            self.models_res[robot_id].eval()
            self.models_ui[robot_id].eval()

            # Synchronized actual speed and error
            v_actual_sync = self.get_synchronized_speed(robot_id, window_ms=10)
            v_error = cmd_speed - v_actual_sync

            # Update integral state (for feature/logging only – NN provides u_I)
            if abs(v_error) > self.min_v_error_for_integral:
                self.v_error_integral[robot_id] = (
                    self.v_error_integral[robot_id] * self.integral_decay + v_error * 0.1  # dt=0.1s
                )
                self.v_error_integral[robot_id] = float(np.clip(
                    self.v_error_integral[robot_id], -self.integral_max, self.integral_max
                ))
            else:
                self.v_error_integral[robot_id] *= 0.99

            if not hasattr(self, 'prev_v_error'):
                self.prev_v_error = {}
            if robot_id in self.prev_v_error and self.prev_v_error[robot_id] * v_error < 0:
                # Soft reset on zero crossing
                self.v_error_integral[robot_id] *= 0.5
            self.prev_v_error[robot_id] = v_error

            # Features
            v_residual = v_actual_sync - cmd_speed
            v_residual_norm = v_residual / 0.15
            speed_diff_norm = self.latest_speed_diff[robot_id] / 0.6
            battery_norm = (self.latest_battery[robot_id] - 2.75) / 2.75
            cmd_speed_norm = cmd_speed / 1.0
            I_norm = self.v_error_integral[robot_id] / max(self.integral_max, 1e-6)

            X = torch.FloatTensor([[v_residual_norm, speed_diff_norm, battery_norm,
                                    cmd_speed_norm, I_norm]])

            # Baseline
            u_physical = self.map_A * cmd_speed + self.map_B

            # NN predictions (residual + integral)
            with torch.no_grad():
                res_hat = float(self.models_res[robot_id](X).item())
                ui_raw = float(self.models_ui[robot_id](X).item())
                ui_hat = ui_raw * self.ui_scale  # amplify integral effect in U-space

            # Expose predicted residual for continuous-learning gate
            try:
                if not hasattr(self, 'latest_predicted_residual'):
                    self.latest_predicted_residual = {}
                self.latest_predicted_residual[robot_id] = res_hat
            except Exception:
                pass

            # Clamp and rate-limit per head
            res_hat = np.clip(res_hat,
                              self.prev_res[robot_id] - self.res_delta_max,
                              self.prev_res[robot_id] + self.res_delta_max)
            self.prev_res[robot_id] = res_hat

            ui_hat = np.clip(ui_hat, -self.ui_max, self.ui_max)
            ui_hat = np.clip(ui_hat,
                             self.prev_ui[robot_id] - self.ui_delta_max,
                             self.prev_ui[robot_id] + self.ui_delta_max)
            self.prev_ui[robot_id] = ui_hat

            # Publish diagnostics (total correction as before)
            total_correction = res_hat + ui_hat
            self.v_residual_pubs[robot_id].publish(Float64(data=float(total_correction)))
            self.integral_correction_pubs[robot_id].publish(Float64(data=float(ui_hat)))
            self.v_error_integral_pubs[robot_id].publish(Float64(data=float(self.v_error_integral[robot_id])))

            # Targets for logging
            battery = self.latest_battery[robot_id]
            raw_slope_for_target = self.local_models[robot_id].get_slope(v_actual_sync, battery)
            mapped_slope_for_target = self.map_dv_du_to_target_range(raw_slope_for_target)
            final_slope_for_target = mapped_slope_for_target + self.dv_du_robot_offsets[robot_id]
            if final_slope_for_target > 1e-6:
                u_ideal_now = cmd_speed / final_slope_for_target
            else:
                u_ideal_now = u_physical
            target_residual_now = u_ideal_now - u_physical
            self.target_residual_pubs[robot_id].publish(Float64(data=float(target_residual_now)))
            self.u_ideal_pubs[robot_id].publish(Float64(data=float(u_ideal_now)))
            self.u_sent_pubs[robot_id].publish(Float64(data=float(u_physical)))

            # Final command
            u_motor = u_physical + res_hat + ui_hat
            u_motor = float(np.clip(u_motor, 0.0, 999.0))
            self.latest_u_sent[robot_id] = u_motor
            self.curr_u_for_slope[robot_id] = u_motor

            # Serialize speed consistent with u and dv/du
            raw_slope = self.local_models[robot_id].get_slope(cmd_speed, battery)
            mapped_slope = self.map_dv_du_to_target_range(raw_slope)
            final_slope = mapped_slope + self.dv_du_robot_offsets[robot_id]
            if final_slope > 1e-6:
                speed_from_motor = float(np.clip(u_motor * final_slope, 0.0, 1.0))
            else:
                speed_from_motor = float(np.clip((u_motor - self.map_B) / self.map_A, 0.0, 1.0))

            fmt = self.robot_cmd_format[robot_id]
            speed_int = int(speed_from_motor * 1000)
            motor_cmd_str = f"{fmt['prefix']}{int(u_motor):03d}{speed_int:03d}{fmt['suffix']}"
            self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))

            corrected_msg = Twist()
            corrected_msg.linear.x = speed_from_motor
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)

        except Exception as e:
            self.get_logger().error(f'TwoHead apply error: {e}')
            motor_cmd = float(np.clip(self.map_A * cmd_speed + self.map_B, 0.0, 999.0))
            self.latest_u_sent[robot_id] = motor_cmd
            self.curr_u_for_slope[robot_id] = motor_cmd
            corrected_msg = Twist()
            corrected_msg.linear.x = cmd_speed
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)

    # ------------------------ Data collection ------------------------ #
    def _collect_residual_data(self):
        """Extend with I_norm feature while keeping targets identical."""
        for rid in [1, 2, 3]:
            if (self.latest_cmd_speed[rid] > 0.01 and self.latest_actual_speed[rid] > 0.01):
                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                u_sent = self.map_A * v_cmd + self.map_B
                battery = self.latest_battery[rid]
                raw_slope = self.local_models[rid].get_slope(v_actual, battery)
                mapped_slope = self.map_dv_du_to_target_range(raw_slope)
                final_slope = mapped_slope + self.dv_du_robot_offsets[rid]
                u_ideal = v_cmd / final_slope if final_slope > 1e-6 else u_sent
                motor_residual = u_ideal - u_sent

                # Publish targets for logger (unchanged)
                self.latest_target_residual[rid] = motor_residual
                self.latest_u_ideal[rid] = u_ideal
                self.latest_u_sent_training[rid] = u_sent
                self.target_residual_pubs[rid].publish(Float64(data=float(motor_residual)))
                self.u_ideal_pubs[rid].publish(Float64(data=float(u_ideal)))
                self.u_sent_pubs[rid].publish(Float64(data=float(u_sent)))

                v_residual = v_actual - v_cmd
                v_residual_norm = v_residual / 0.15
                speed_diff_norm = self.latest_speed_diff[rid] / 0.6
                battery_norm = (battery - 2.75) / 2.75
                cmd_speed_norm = v_cmd / 1.0
                I_norm = self.v_error_integral[rid] / max(self.integral_max, 1e-6)

                self.data_buffers[rid].append({
                    'v_residual_norm': v_residual_norm,
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'cmd_speed_norm': cmd_speed_norm,
                    'I_norm': I_norm,
                    'target': float(motor_residual),
                    'cmd_speed': float(v_cmd),
                    'actual_speed': float(v_actual),
                    'battery_raw': float(battery),
                })

    def _collect_performance_data(self):
        """Extend with I_norm and keep residual target; add v_cmd/v_actual (use v_actual in loss)."""
        for rid in [1, 2, 3]:
            if (self.latest_cmd_speed[rid] > 0.01 and self.latest_actual_speed[rid] > 0.01 and
                hasattr(self, 'latest_predicted_residual') and rid in getattr(self, 'latest_predicted_residual', {})):

                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                battery = self.latest_battery[rid]
                raw_slope = self.local_models[rid].get_slope(v_actual, battery)
                mapped_slope = self.map_dv_du_to_target_range(raw_slope)
                final_slope = mapped_slope + self.dv_du_robot_offsets[rid]
                u_sent = self.map_A * v_cmd + self.map_B
                u_ideal = v_cmd / final_slope if final_slope > 1e-6 else u_sent
                target_residual = u_ideal - u_sent

                # Publish targets for logger (unchanged)
                self.latest_target_residual[rid] = target_residual
                self.latest_u_ideal[rid] = u_ideal
                self.latest_u_sent_training[rid] = u_sent
                self.target_residual_pubs[rid].publish(Float64(data=float(target_residual)))
                self.u_ideal_pubs[rid].publish(Float64(data=float(u_ideal)))
                self.u_sent_pubs[rid].publish(Float64(data=float(u_sent)))

                v_residual_norm = (v_actual - v_cmd) / 0.15
                speed_diff_norm = self.latest_speed_diff[rid] / 0.6
                battery_norm = (battery - 2.75) / 2.75
                cmd_speed_norm = v_cmd / 1.0
                I_norm = self.v_error_integral[rid] / max(self.integral_max, 1e-6)

                self.performance_buffers[rid].append({
                    'v_residual_norm': v_residual_norm,
                    'speed_diff': speed_diff_norm,
                    'battery': battery_norm,
                    'cmd_speed_norm': cmd_speed_norm,
                    'I_norm': I_norm,
                    'target_residual': float(target_residual),
                    'v_cmd': float(v_cmd),
                    'v_actual': float(v_actual),
                    'battery_raw': float(battery),
                })

    # ------------------------ Training ------------------------ #
    def _build_X_tensor(self, data_list):
        return torch.FloatTensor([
            [d['v_residual_norm'], d['speed_diff'], d['battery'], d['cmd_speed_norm'], d['I_norm']]
            for d in data_list
        ])

    def _u_phys_tensor(self, data_list):
        return torch.FloatTensor([self.map_A * d['v_cmd'] + self.map_B if 'v_cmd' in d else self.map_A * d['cmd_speed'] + self.map_B for d in data_list]).unsqueeze(1)

    def _dvdu_tensor(self, data_list, rid):
        # Use actual speed for dv/du lookup during training with per-robot model
        vals = []
        for d in data_list:
            v = float(d.get('actual_speed', d.get('v_actual', 0.0)))
            b = float(d.get('battery_raw', 5.0))
            raw = self.local_models[rid].get_slope(v, b)
            m = self.map_dv_du_to_target_range(raw)
            vals.append(m)
        return torch.FloatTensor(vals).unsqueeze(1)

    def _train_residual_phase(self, rid):
        if len(self.data_buffers[rid]) < self.batch_size:
            return
        data = list(self.data_buffers[rid])
        X = self._build_X_tensor(data)
        y_res = torch.FloatTensor([[d['target']] for d in data])

        n_samples = len(data)
        n_batches = n_samples // self.batch_size
        self.models_res[rid].train()
        total_loss = 0.0

        for _ in range(min(5, n_batches)):
            idx = np.random.choice(n_samples, self.batch_size, replace=False)
            Xb = X[idx]
            yb = y_res[idx]
            self.optimizers_res[rid].zero_grad()
            res_hat = self.models_res[rid](Xb)
            loss = nn.SmoothL1Loss()(res_hat, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.models_res[rid].parameters(), max_norm=1.0)
            self.optimizers_res[rid].step()
            total_loss += float(loss.item())
            self.training_steps[rid] += 1

        if n_batches > 0:
            avg = total_loss / min(5, n_batches)
            self.get_logger().debug(f'[2H] R{rid}: phase1 loss={avg:.6f} buf={len(self.data_buffers[rid])}')

    def _get_loss_weights(self, training_step):
        """Override: time-based α/β schedule for two-head training.

        β schedule (requested):
          - 0–100s:   β=0.05
          - 100–200s: β=0.30
          - >200s:    β=1.00
        """
        try:
            if getattr(self, 'start_time', None) is None:
                elapsed = 0.0
            else:
                elapsed = max(0.0, time.time() - self.start_time - getattr(self, 'startup_delay', 0.0))
        except Exception:
            elapsed = 0.0

        if elapsed < 100.0:
            return 1.0, 0.05
        elif elapsed < 200.0:
            return 0.7, 0.30
        else:
            return 0.1, 1.00

    def _get_gamma_weight(self, training_step):
        """Time-based γ schedule (kept the same as previous β values).

        0–100s:   γ=0.1
        100–200s: γ=0.3
        >200s:    γ=1.0
        """
        try:
            if getattr(self, 'start_time', None) is None:
                elapsed = 0.0
            else:
                elapsed = max(0.0, time.time() - self.start_time - getattr(self, 'startup_delay', 0.0))
        except Exception:
            elapsed = 0.0

        if elapsed < 100.0:
            return 0.1
        elif elapsed < 200.0:
            return 0.3
        else:
            return 1.0

    def _train_continuous_phase(self, rid):
        if len(self.performance_buffers[rid]) < self.batch_size:
            return
        data = list(self.performance_buffers[rid])
        X = self._build_X_tensor(data)
        y_res = torch.FloatTensor([[d['target_residual']] for d in data])
        u_phys = self._u_phys_tensor(data)
        v_act = torch.FloatTensor([[d['v_actual']] for d in data])
        v_cmd = torch.FloatTensor([[d['v_cmd']] for d in data])
        dvdu = self._dvdu_tensor(data, rid)

        alpha, beta = self._get_loss_weights(self.training_steps[rid])
        gamma = self._get_gamma_weight(self.training_steps[rid])
        n_samples = len(data)
        n_batches = n_samples // self.batch_size
        self.models_res[rid].train()
        self.models_ui[rid].train()
        total_res, total_perf, total_cmd, total = 0.0, 0.0, 0.0, 0.0
        ui_reg_w = 0.001

        for _ in range(min(3, n_batches)):
            idx = np.random.choice(n_samples, self.batch_size, replace=False)
            Xb, yb_res = X[idx], y_res[idx]
            u_phys_b = u_phys[idx]
            v_actual_b = v_act[idx]
            v_cmd_b = v_cmd[idx]
            dvdu_b = dvdu[idx]

            # Stage 1: update residual network with residual loss only
            self.optimizers_res[rid].zero_grad()
            res_hat = self.models_res[rid](Xb)
            loss_res = nn.SmoothL1Loss()(res_hat, yb_res)
            (alpha * loss_res).backward()
            torch.nn.utils.clip_grad_norm_(self.models_res[rid].parameters(), max_norm=1.0)
            self.optimizers_res[rid].step()

            # Stage 2: update ONLY integral network with V-space performance loss (v_pred vs v_actual)
            self.optimizers_ui[rid].zero_grad()
            with torch.no_grad():
                res_hat_det = self.models_res[rid](Xb)
            ui_hat2 = self.models_ui[rid](Xb)
            u_total = u_phys_b + res_hat_det + (self.ui_scale * ui_hat2)
            v_pred = torch.clamp(u_total * dvdu_b, 0.0, 1.0)
            loss_perf = nn.SmoothL1Loss()(v_pred, v_actual_b)
            # Additional command-tracking loss: v_pred vs v_mpc (v_cmd)
            loss_cmd = nn.SmoothL1Loss()(v_pred, v_cmd_b)
            # Regularize unscaled integral output lightly
            loss_ui_reg = ui_reg_w * torch.mean(ui_hat2**2)
            perf_obj = beta * loss_perf + gamma * loss_cmd + loss_ui_reg
            perf_obj.backward()
            torch.nn.utils.clip_grad_norm_(self.models_ui[rid].parameters(), max_norm=1.0)
            self.optimizers_ui[rid].step()

            total_res += float(loss_res.item())
            total_perf += float(loss_perf.item())
            total_cmd += float(loss_cmd.item())
            total += float((alpha * loss_res).item() + (beta * loss_perf).item() + (gamma * loss_cmd).item() + float(loss_ui_reg.item()))
            self.training_steps[rid] += 1

        if n_batches > 0:
            k = min(3, n_batches)
            self.get_logger().debug(
                f'[2H] R{rid}: L={total/k:.6f} (a*Res={alpha*total_res/k:.6f} + b*Perf={beta*total_perf/k:.6f} + g*Cmd={gamma*total_cmd/k:.6f} + reg) buf={len(self.performance_buffers[rid])}'
            )

    # ------------------------ Persistence ------------------------ #
    def save_models(self):
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_perl_two_head.pth')
            torch.save({
                'residual_state_dict': self.models_res[rid].state_dict(),
                'integral_state_dict': self.models_ui[rid].state_dict(),
                'res_optimizer_state_dict': self.optimizers_res[rid].state_dict(),
                'ui_optimizer_state_dict': self.optimizers_ui[rid].state_dict(),
                'buffer_size': len(self.data_buffers[rid]),
                'dv_du_grid': self.local_models[rid].grid,
                'dv_du_count': self.local_models[rid].count,
            }, model_path)
            total_samples = int(np.sum(self.local_models[rid].count))
            bins_with_data = int(np.sum(self.local_models[rid].count > 0))
            self.get_logger().info(
                f'[2H] Saved model R{rid} → {model_path} (bins={bins_with_data}, samples={total_samples})'
            )

    def load_models(self):
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_perl_two_head.pth')
            if os.path.exists(model_path):
                ckpt = torch.load(model_path)
                try:
                    if 'residual_state_dict' in ckpt and 'integral_state_dict' in ckpt:
                        self.models_res[rid].load_state_dict(ckpt['residual_state_dict'])
                        self.models_ui[rid].load_state_dict(ckpt['integral_state_dict'])
                        if 'res_optimizer_state_dict' in ckpt:
                            self.optimizers_res[rid].load_state_dict(ckpt['res_optimizer_state_dict'])
                        if 'ui_optimizer_state_dict' in ckpt:
                            self.optimizers_ui[rid].load_state_dict(ckpt['ui_optimizer_state_dict'])
                    elif 'model_state_dict' in ckpt:
                        # Backward compatibility: load old combined model into residual net
                        self.models_res[rid].load_state_dict(ckpt['model_state_dict'])
                    else:
                        self.get_logger().warn(f'[2H] No recognized weights in {model_path}')
                except Exception as e:
                    self.get_logger().warn(f'[2H] Could not load weights for R{rid}: {e}')
                if 'dv_du_grid' in ckpt:
                    self.local_models[rid].grid = ckpt['dv_du_grid']
                    self.local_models[rid].count = ckpt['dv_du_count']
        self.update_global_dv_du_range()


def main():
    rclpy.init()
    node = PERLTwoHeadNode()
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
