#!/usr/bin/env python3
"""
PERL Three-Head Residual Learning Node

Extends the dual-head controller with a third head that learns a bounded dv/du
correction from real robot feedback. The residual and adaptive-integral heads remain
unchanged; the new head outputs a delta that nudges the analytic slope, giving
motor-specific calibration without losing the existing safety rails.
"""
import os
import time
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rclpy
from std_msgs.msg import Float64, String
from geometry_msgs.msg import Twist

from .residual_learning_node_motor_cmd import PERLNode


def _to_tensor(values: List[List[float]]) -> torch.FloatTensor:
    return torch.FloatTensor(values)


class ThreeHeadResidualNN(nn.Module):
    """Predict residual correction, adaptive integral, and dv/du delta."""

    def __init__(self, input_dim: int = 5, hidden_dim: int = 32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        self.head_res = nn.Linear(hidden_dim, 1)
        self.head_ui = nn.Linear(hidden_dim, 1)
        self.head_dvdu = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor):
        z = self.relu(self.fc1(x))
        z = self.dropout(z)
        z = self.relu(self.fc2(z))
        z = self.dropout(z)
        residual = self.head_res(z)
        u_i_hat = self.head_ui(z)
        delta_s = self.head_dvdu(z)
        return residual, u_i_hat, delta_s


class PERLThreeHeadNode(PERLNode):
    """Dual-head PERL node enhanced with a learnable slope delta head."""

    def __init__(self):
        super().__init__()

        self.models = {
            1: ThreeHeadResidualNN(input_dim=5),
            2: ThreeHeadResidualNN(input_dim=5),
            3: ThreeHeadResidualNN(input_dim=5),
        }
        self.optimizers = {
            rid: optim.Adam(self.models[rid].parameters(), lr=self.learning_rate)
            for rid in [1, 2, 3]
        }

        # Disable explicit Ki path, we rely on the NN head for integral action
        self.use_explicit_integral_fb = False

        # Runtime clamps
        self.ui_max = 60.0
        self.ui_delta_max = 5.0
        self.res_delta_max = 10.0
        self.delta_s_limit = 2.0e-4  # ~15% of nominal slope
        self.delta_s_rate = 5.0e-5

        self.prev_ui: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_res: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_delta_s: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}

        nominal = 1.0 / self.map_A
        self.last_dvdu_true: Dict[int, float] = {1: nominal, 2: nominal, 3: nominal}
        self.last_dvdu_hat: Dict[int, float] = {1: nominal, 2: nominal, 3: nominal}
        # Soft-start blending for dv/du delta to avoid initial dips
        self.dvdu_blend: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.dvdu_blend_rate: float = 0.02  # per call; ~5s to full effect at 10Hz

        # Loss weights (phase1 = initial supervised fit, phase2 = perf fine-tune)
        self.gamma_slope_phase1 = 0.3
        self.gamma_slope_phase2 = 0.1
        self.gamma_actual_phase1 = 0.2
        self.gamma_actual_phase2 = 0.05

        self.model_dir = os.path.expanduser('~/PERL/models_three_head')
        os.makedirs(self.model_dir, exist_ok=True)

        self.load_models()
        self.get_logger().info('PERL Three-Head node initialized (residual + adaptive I + dv/du delta)')

        # Publishers for diagnostics of learned slope
        self.dv_du_hat_pubs = {}
        self.dv_du_delta_pubs = {}
        for rid in [1, 2, 3]:
            self.dv_du_hat_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/dv_du_hat', 10)
            self.dv_du_delta_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/dv_du_delta', 10)

    # ------------------------ Helpers ------------------------ #
    def _bounded_delta(self, robot_id: int, raw_delta: float) -> float:
        delta = self.delta_s_limit * np.tanh(raw_delta)
        delta = np.clip(
            delta,
            self.prev_delta_s[robot_id] - self.delta_s_rate,
            self.prev_delta_s[robot_id] + self.delta_s_rate,
        )
        self.prev_delta_s[robot_id] = delta
        return delta

    def _effective_slope(self, robot_id: int, base_slope: float, delta: float) -> float:
        blended = base_slope + delta
        blended = float(np.clip(blended, self.dv_du_target_min, self.dv_du_target_max))
        blended += self.dv_du_robot_offsets[robot_id]
        return max(blended, 1e-6)

    def _stats_tensor(self, data_list, key: str) -> torch.FloatTensor:
        vals = [float(item[key]) for item in data_list]
        return torch.FloatTensor(vals).unsqueeze(1)

    # ------------------------ Inference path ------------------------ #
    def apply_perl_correction(self, robot_id, cmd_speed):
        try:
            self.models[robot_id].eval()

            v_actual_sync = self.get_synchronized_speed(robot_id, window_ms=10)
            v_error = cmd_speed - v_actual_sync

            if abs(v_error) > self.min_v_error_for_integral:
                self.v_error_integral[robot_id] = (
                    self.v_error_integral[robot_id] * self.integral_decay + v_error * 0.1
                )
                self.v_error_integral[robot_id] = float(
                    np.clip(self.v_error_integral[robot_id], -self.integral_max, self.integral_max)
                )
            else:
                self.v_error_integral[robot_id] *= 0.99

            if not hasattr(self, 'prev_v_error'):
                self.prev_v_error = {}
            if robot_id in self.prev_v_error and self.prev_v_error[robot_id] * v_error < 0:
                self.v_error_integral[robot_id] *= 0.5
            self.prev_v_error[robot_id] = v_error

            v_residual = v_actual_sync - cmd_speed
            v_residual_norm = v_residual / 0.15
            speed_diff_norm = self.latest_speed_diff[robot_id] / 0.6
            battery_norm = (self.latest_battery[robot_id] - 2.75) / 2.75
            cmd_speed_norm = cmd_speed / 1.0
            I_norm = self.v_error_integral[robot_id] / max(self.integral_max, 1e-6)

            X = torch.FloatTensor([
                [v_residual_norm, speed_diff_norm, battery_norm, cmd_speed_norm, I_norm]
            ])

            u_physical = self.map_A * cmd_speed + self.map_B
            battery = self.latest_battery[robot_id]
            base_slope_raw = self.local_models[robot_id].get_slope(cmd_speed, battery)
            base_slope = self.map_dv_du_to_target_range(base_slope_raw)

            with torch.no_grad():
                res_hat_t, ui_hat_t, delta_raw_t = self.models[robot_id](X)
                res_hat = float(res_hat_t.item())
                ui_hat = float(ui_hat_t.item())
                delta_raw = float(delta_raw_t.item())

            # Gate for performance buffer: expose latest predicted residual
            try:
                if not hasattr(self, 'latest_predicted_residual'):
                    self.latest_predicted_residual = {}
                self.latest_predicted_residual[robot_id] = res_hat
            except Exception:
                pass

            res_hat = np.clip(
                res_hat,
                self.prev_res[robot_id] - self.res_delta_max,
                self.prev_res[robot_id] + self.res_delta_max,
            )
            self.prev_res[robot_id] = res_hat

            ui_hat = np.clip(ui_hat, -self.ui_max, self.ui_max)
            ui_hat = np.clip(
                ui_hat,
                self.prev_ui[robot_id] - self.ui_delta_max,
                self.prev_ui[robot_id] + self.ui_delta_max,
            )
            self.prev_ui[robot_id] = ui_hat

            delta_s = self._bounded_delta(robot_id, delta_raw)
            # Ramp-in the learned slope to prevent immediate slow-downs
            if self.correction_active:
                self.dvdu_blend[robot_id] = float(min(1.0, self.dvdu_blend[robot_id] + self.dvdu_blend_rate))
            else:
                self.dvdu_blend[robot_id] = 0.0
            w = self.dvdu_blend[robot_id]
            # Flip delta sign so positive delta reduces dv/du (increases du/dv),
            # which raises required U when robot is under-speed.
            dvdu_eff = self._effective_slope(robot_id, base_slope, -w * delta_s)
            self.last_dvdu_hat[robot_id] = dvdu_eff

            # Publish learned slope diagnostics
            self.dv_du_hat_pubs[robot_id].publish(Float64(data=float(dvdu_eff)))
            self.dv_du_delta_pubs[robot_id].publish(Float64(data=float(dvdu_eff - base_slope)))

            total_correction = res_hat + ui_hat
            self.v_residual_pubs[robot_id].publish(Float64(data=float(total_correction)))
            self.integral_correction_pubs[robot_id].publish(Float64(data=float(ui_hat)))
            self.v_error_integral_pubs[robot_id].publish(Float64(data=float(self.v_error_integral[robot_id])))

            if dvdu_eff > 1e-6:
                u_ideal_now = cmd_speed / dvdu_eff
            else:
                u_ideal_now = u_physical
            target_residual_now = u_ideal_now - u_physical
            self.target_residual_pubs[robot_id].publish(Float64(data=float(target_residual_now)))
            self.u_ideal_pubs[robot_id].publish(Float64(data=float(u_ideal_now)))
            self.u_sent_pubs[robot_id].publish(Float64(data=float(u_physical)))

            u_motor = u_physical + res_hat + ui_hat
            u_motor = float(np.clip(u_motor, 0.0, 999.0))
            self.latest_u_sent[robot_id] = u_motor
            self.curr_u_for_slope[robot_id] = u_motor

            speed_from_motor = float(np.clip(u_motor * dvdu_eff, 0.0, 1.0))
            fmt = self.robot_cmd_format[robot_id]
            speed_int = int(speed_from_motor * 1000)
            motor_cmd_str = f"{fmt['prefix']}{int(u_motor):03d}{speed_int:03d}{fmt['suffix']}"
            self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))

            corrected_msg = Twist()
            corrected_msg.linear.x = speed_from_motor
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)

        except Exception as exc:
            self.get_logger().error(f'ThreeHead apply error: {exc}')
            motor_cmd = float(np.clip(self.map_A * cmd_speed + self.map_B, 0.0, 999.0))
            self.latest_u_sent[robot_id] = motor_cmd
            self.curr_u_for_slope[robot_id] = motor_cmd
            corrected_msg = Twist()
            corrected_msg.linear.x = cmd_speed
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)

    # ------------------------ Data collection ------------------------ #
    def update_dv_du_mpc_synchronized(self, robot_id):
        if not self.learning_active:
            return

        u_now = self.latest_u_sent[robot_id]
        v_now = self.get_synchronized_speed(robot_id, window_ms=10)

        self.mpc_cycle_count[robot_id] += 1
        self.prev_u_mpc[robot_id] = u_now
        self.prev_v_mpc[robot_id] = v_now

        if self.mpc_cycle_count[robot_id] % 10 == 0:
            if (
                self.prev_u_mpc_10cycles[robot_id] is not None
                and self.prev_v_mpc_10cycles[robot_id] is not None
            ):
                u_prev = self.prev_u_mpc_10cycles[robot_id]
                v_prev = self.prev_v_mpc_10cycles[robot_id]
                du = u_now - u_prev
                dv = v_now - v_prev

                if abs(du) >= self.local_models[robot_id].min_du:
                    raw_slope = max(0.0, dv / du)
                    self.last_dvdu_true[robot_id] = raw_slope
                    current_slope = self.local_models[robot_id].update(
                        u_prev, u_now, v_prev, v_now, self.latest_battery[robot_id]
                    )
                    self.update_global_dv_du_range()

                    nominal = 1.0 / self.map_A
                    if abs(current_slope - nominal) > 0.0001:
                        self.get_logger().debug(
                            f'R{robot_id} 1.0s-SYNC: du={du:.1f}, dv={dv:.4f}, slope={current_slope:.6f}, '
                            f'battery={self.latest_battery[robot_id]:.2f}V'
                        )

            self.prev_u_mpc_10cycles[robot_id] = u_now
            self.prev_v_mpc_10cycles[robot_id] = v_now

    def _collect_residual_data(self):
        for rid in [1, 2, 3]:
            if self.latest_cmd_speed[rid] > 0.01 and self.latest_actual_speed[rid] > 0.01:
                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                u_sent = self.map_A * v_cmd + self.map_B
                battery = self.latest_battery[rid]

                raw_slope = self.local_models[rid].get_slope(v_actual, battery)
                mapped_slope = self.map_dv_du_to_target_range(raw_slope)
                dvdu_true = self.last_dvdu_true.get(rid, raw_slope)
                dvdu_true_mapped = self.map_dv_du_to_target_range(dvdu_true)
                final_slope = max(self.last_dvdu_hat[rid], 1e-6)

                if final_slope > 1e-6:
                    u_ideal = v_cmd / final_slope
                else:
                    u_ideal = u_sent
                motor_residual = u_ideal - u_sent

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

                self.data_buffers[rid].append(
                    {
                        'v_residual_norm': v_residual_norm,
                        'speed_diff': speed_diff_norm,
                        'battery': battery_norm,
                        'cmd_speed_norm': cmd_speed_norm,
                        'I_norm': I_norm,
                        'target': float(motor_residual),
                        'cmd_speed': float(v_cmd),
                        'v_actual': float(v_actual),
                        'dvdu_base': float(mapped_slope),
                        'dvdu_true': float(dvdu_true_mapped),
                    }
                )

    def _collect_performance_data(self):
        for rid in [1, 2, 3]:
            if (
                self.latest_cmd_speed[rid] > 0.01
                and self.latest_actual_speed[rid] > 0.01
                and hasattr(self, 'latest_predicted_residual')
                and rid in getattr(self, 'latest_predicted_residual', {})
            ):
                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                battery = self.latest_battery[rid]
                raw_slope = self.local_models[rid].get_slope(v_actual, battery)
                mapped_slope = self.map_dv_du_to_target_range(raw_slope)
                dvdu_true = self.last_dvdu_true.get(rid, raw_slope)
                dvdu_true_mapped = self.map_dv_du_to_target_range(dvdu_true)

                final_slope = max(self.last_dvdu_hat[rid], 1e-6)
                u_sent = self.map_A * v_cmd + self.map_B
                if final_slope > 1e-6:
                    u_ideal = v_cmd / final_slope
                else:
                    u_ideal = u_sent
                target_residual = u_ideal - u_sent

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

                self.performance_buffers[rid].append(
                    {
                        'v_residual_norm': v_residual_norm,
                        'speed_diff': speed_diff_norm,
                        'battery': battery_norm,
                        'cmd_speed_norm': cmd_speed_norm,
                        'I_norm': I_norm,
                        'target_residual': float(target_residual),
                        'v_cmd': float(v_cmd),
                        'v_actual': float(v_actual),
                        'dvdu_base': float(mapped_slope),
                        'dvdu_true': float(dvdu_true_mapped),
                    }
                )

    # ------------------------ Training ------------------------ #
    def _build_X_tensor(self, data_list):
        return _to_tensor(
            [
                [
                    d['v_residual_norm'],
                    d['speed_diff'],
                    d['battery'],
                    d['cmd_speed_norm'],
                    d['I_norm'],
                ]
                for d in data_list
            ]
        )

    def _train_residual_phase(self, rid):
        if len(self.data_buffers[rid]) < self.batch_size:
            return
        data = list(self.data_buffers[rid])
        X = self._build_X_tensor(data)
        dvdu_base = self._stats_tensor(data, 'dvdu_base')
        dvdu_true = self._stats_tensor(data, 'dvdu_true')
        v_cmd_tensor = self._stats_tensor(data, 'cmd_speed')
        v_actual = self._stats_tensor(data, 'v_actual')
        u_phys = v_cmd_tensor * self.map_A + self.map_B
        target = self._stats_tensor(data, 'target')

        n_samples = len(data)
        n_batches = n_samples // self.batch_size
        self.models[rid].train()

        total_loss = 0.0
        for _ in range(min(5, n_batches)):
            idx = np.random.choice(n_samples, self.batch_size, replace=False)
            idx_tensor = torch.tensor(idx, dtype=torch.long)
            Xb = X[idx]
            base_b = dvdu_base[idx_tensor]
            true_b = dvdu_true[idx_tensor]
            v_cmd_b = v_cmd_tensor[idx_tensor]
            v_actual_b = v_actual[idx_tensor]
            u_phys_b = u_phys[idx_tensor]
            target_b = target[idx_tensor]

            self.optimizers[rid].zero_grad()
            res_hat, ui_hat, delta_raw = self.models[rid](Xb)
            delta_s = self.delta_s_limit * torch.tanh(delta_raw)
            # Flip sign: positive delta_s reduces dv/du
            dvdu_hat = torch.clamp(base_b - delta_s, self.dv_du_target_min, self.dv_du_target_max)
            u_total = u_phys_b + res_hat + ui_hat
            v_pred_cmd = torch.clamp(u_total * dvdu_hat.detach(), 0.0, 1.0)
            v_pred_act = torch.clamp(u_total * dvdu_hat, 0.0, 1.0)

            loss_res = nn.SmoothL1Loss()(res_hat, target_b)
            loss_perf = nn.SmoothL1Loss()(v_pred_cmd, v_cmd_b)
            loss_actual = nn.SmoothL1Loss()(v_pred_act, v_actual_b)
            loss_slope = nn.SmoothL1Loss()(dvdu_hat, true_b)
            loss_ui_reg = 0.01 * torch.mean(ui_hat**2)

            loss = (
                loss_res
                + loss_perf
                + self.gamma_actual_phase1 * loss_actual
                + self.gamma_slope_phase1 * loss_slope
                + loss_ui_reg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.models[rid].parameters(), max_norm=1.0)
            self.optimizers[rid].step()
            total_loss += float(loss.item())
            self.training_steps[rid] += 1

        if n_batches > 0:
            avg = total_loss / min(5, n_batches)
            self.get_logger().debug(f'[3H] R{rid}: phase1 loss={avg:.6f} buf={len(self.data_buffers[rid])}')

    def _train_continuous_phase(self, rid):
        if len(self.performance_buffers[rid]) < self.batch_size:
            return
        data = list(self.performance_buffers[rid])
        X = self._build_X_tensor(data)
        dvdu_base = self._stats_tensor(data, 'dvdu_base')
        dvdu_true = self._stats_tensor(data, 'dvdu_true')
        v_cmd_tensor = self._stats_tensor(data, 'v_cmd')
        v_actual = self._stats_tensor(data, 'v_actual')
        u_phys = v_cmd_tensor * self.map_A + self.map_B
        target = self._stats_tensor(data, 'target_residual')

        n_samples = len(data)
        n_batches = n_samples // self.batch_size
        self.models[rid].train()

        total_loss = 0.0
        for _ in range(min(3, n_batches)):
            idx = np.random.choice(n_samples, self.batch_size, replace=False)
            idx_tensor = torch.tensor(idx, dtype=torch.long)
            Xb = X[idx]
            base_b = dvdu_base[idx_tensor]
            true_b = dvdu_true[idx_tensor]
            v_cmd_b = v_cmd_tensor[idx_tensor]
            v_actual_b = v_actual[idx_tensor]
            u_phys_b = u_phys[idx_tensor]
            target_b = target[idx_tensor]

            self.optimizers[rid].zero_grad()
            res_hat, ui_hat, delta_raw = self.models[rid](Xb)
            delta_s = self.delta_s_limit * torch.tanh(delta_raw)
            # Flip sign in phase 2 as well
            dvdu_hat = torch.clamp(base_b - delta_s, self.dv_du_target_min, self.dv_du_target_max)
            u_total = u_phys_b + res_hat + ui_hat
            v_pred_cmd = torch.clamp(u_total * dvdu_hat.detach(), 0.0, 1.0)
            v_pred_act = torch.clamp(u_total * dvdu_hat, 0.0, 1.0)

            loss_res = nn.SmoothL1Loss()(res_hat, target_b)
            loss_perf = nn.SmoothL1Loss()(v_pred_cmd, v_cmd_b)
            loss_actual = nn.SmoothL1Loss()(v_pred_act, v_actual_b)
            loss_slope = nn.SmoothL1Loss()(dvdu_hat, true_b)
            loss_ui_reg = 0.01 * torch.mean(ui_hat**2)

            loss = (
                loss_res
                + loss_perf
                + self.gamma_actual_phase2 * loss_actual
                + self.gamma_slope_phase2 * loss_slope
                + loss_ui_reg
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.models[rid].parameters(), max_norm=1.0)
            self.optimizers[rid].step()
            total_loss += float(loss.item())
            self.training_steps[rid] += 1

        if n_batches > 0:
            avg = total_loss / min(3, n_batches)
            self.get_logger().debug(f'[3H] R{rid}: phase2 loss={avg:.6f} buf={len(self.performance_buffers[rid])}')

    # ------------------------ Persistence ------------------------ #
    def save_models(self):
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_perl_three_head.pth')
            torch.save(
                {
                    'model_state_dict': self.models[rid].state_dict(),
                    'optimizer_state_dict': self.optimizers[rid].state_dict(),
                    'dv_du_grid': self.local_models[rid].grid,
                    'dv_du_count': self.local_models[rid].count,
                    'prev_delta_s': self.prev_delta_s[rid],
                },
                model_path,
            )
            total_samples = int(np.sum(self.local_models[rid].count))
            bins_with_data = int(np.sum(self.local_models[rid].count > 0))
            self.get_logger().info(
                f'[3H] Saved model R{rid} → {model_path} (bins={bins_with_data}, samples={total_samples})'
            )

    def load_models(self):
        for rid in [1, 2, 3]:
            model_path = os.path.join(self.model_dir, f'robot_{rid}_perl_three_head.pth')
            if os.path.exists(model_path):
                ckpt = torch.load(model_path)
                try:
                    self.models[rid].load_state_dict(ckpt['model_state_dict'])
                    self.optimizers[rid].load_state_dict(ckpt['optimizer_state_dict'])
                except Exception as exc:
                    self.get_logger().warn(f'[3H] Could not load weights for R{rid}: {exc}')
                if 'dv_du_grid' in ckpt:
                    self.local_models[rid].grid = ckpt['dv_du_grid']
                    self.local_models[rid].count = ckpt['dv_du_count']
                if 'prev_delta_s' in ckpt:
                    self.prev_delta_s[rid] = float(ckpt['prev_delta_s'])
        self.update_global_dv_du_range()


def main():
    rclpy.init()
    node = PERLThreeHeadNode()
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
