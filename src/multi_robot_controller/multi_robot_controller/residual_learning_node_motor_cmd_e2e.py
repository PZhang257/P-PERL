#!/usr/bin/env python3
"""
PERL End-to-End Motor Command Node (E2E)

Goal
- Learn an end-to-end mapping v_hat = f(u, speed_diff, battery) from data.
- During deploy, invert this mapping online to compute u for a desired v_cmd
  by solving argmin_u (f(u, sdiff, bat) - v_cmd)^2 with autograd.
- Keep other nodes unchanged (MPC, robot interface, logger). Maintain
  the same topics for compatibility: publish motor command string and
  corrected_cmd_vel; also publish u_sent for the logger.

Training
- Initial training phase collects tuples (u_sent, speed_diff, battery, v_actual)
  while we pass through the physical model u = A*v_cmd + B.
- Trains with SmoothL1 loss between v_hat and measured v_actual.
- After training window, switch to deploy mode and continue online learning
  (incremental mini-batch updates from fresh data).

Inference (deploy)
- Given v_cmd from MPC and current (speed_diff, battery), solve for u
  using a few gradient steps on the E2E model so that v_hat ≈ v_cmd.
- Apply clamps and rate limits to u for safety, then publish the motor string.
"""
import os
import time
import threading
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String, Bool
from geometry_msgs.msg import Twist


class E2ENet(nn.Module):
    """3-input → speed output: [u_norm, speed_diff_norm, battery_norm] → v_hat"""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(3, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.relu(self.fc1(x))
        z = self.dropout(z)
        z = self.relu(self.fc2(z))
        z = self.dropout(z)
        return self.fc3(z)


class PERLE2ENode(Node):
    def __init__(self):
        super().__init__('perl_e2e_node')

        # Configurable mapping used only for initial pass-through during training
        self._load_motor_map()

        # Training and buffers
        self.startup_delay = 5.0
        self.training_duration = 110.0
        self.batch_size = 32
        self.learning_rate = 0.001
        self.buffer_size = 6000

        # Continuous learning and rate limits
        self.continuous_learning = True
        self.u_min, self.u_max = 0.0, 999.0
        self.u_delta_max = 60.0  # max change in u per MPC cycle

        # Data buffers per robot
        self.data_buffers = {
            1: deque(maxlen=self.buffer_size),
            2: deque(maxlen=self.buffer_size),
            3: deque(maxlen=self.buffer_size),
        }

        # Models and optimizers
        self.models = {rid: E2ENet(hidden_dim=64) for rid in (1, 2, 3)}
        self.optimizers = {
            rid: optim.Adam(self.models[rid].parameters(), lr=self.learning_rate)
            for rid in (1, 2, 3)
        }

        # State flags
        self.system_active = False
        self.learning_active = False
        self.correction_active = False
        self.start_time = None

        # Latest signals
        self.latest_speed_diff = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_battery = {1: 5.0, 2: 5.0, 3: 5.0}
        self.latest_cmd_speed = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_actual_speed = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_u_sent = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_u_sent = {1: 0.0, 2: 0.0, 3: 0.0}

        # Robot command formats (compat with interface/logger)
        self.robot_cmd_format = {
            1: {'prefix': 'FF', 'suffix': 'E'},
            2: {'prefix': 'AA', 'suffix': 'B'},
            3: {'prefix': 'GG', 'suffix': 'H'}
        }

        # Lock to coordinate model training and inversion
        self.model_lock = threading.Lock()

        # Test mode: after phase one, drive robot purely by NN
        # No trust-region fallback and no per-cycle Δu rate limit (still clamp to bounds)
        self.declare_parameter('e2e_test_no_limits', False)
        self.test_no_limits = bool(self.get_parameter('e2e_test_no_limits').value)
        if self.test_no_limits:
            self.get_logger().warn('E2E TEST MODE: NN controls directly after training (no fallback, no Δu limit)')

        # Publishers used by existing stack
        self.corrected_cmd_pubs = {}
        self.motor_cmd_str_pubs = {}
        self.u_sent_pubs = {}
        # New diagnostics for logging
        self.u_e2e_pubs = {}
        self.u_e2e_raw_pubs = {}
        self.u_phys_pubs = {}
        self.v_physical_pubs = {}
        self.v_pred_nn_pubs = {}
        # Preview topics for raw NN proposal
        self.motor_cmd_str_e2e_raw_pubs = {}
        self.v_pred_nn_raw_pubs = {}
        # Fallback status diagnostics
        self.e2e_used_fallback_pubs = {}
        self.e2e_loss0_pubs = {}
        self.e2e_lossf_pubs = {}
        self.e2e_improvement_pubs = {}
        for rid in (1, 2, 3):
            self.corrected_cmd_pubs[rid] = self.create_publisher(
                Twist, f'/robot_{rid}/corrected_cmd_vel', 10)
            self.motor_cmd_str_pubs[rid] = self.create_publisher(
                String, f'/robot_{rid}/motor_cmd_string', 10)
            # Logger expects this topic name for physical command
            self.u_sent_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/u_sent', 10)
            # New diagnostic publishers
            self.u_e2e_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/u_e2e', 10)
            self.u_e2e_raw_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/u_e2e_raw', 10)
            self.u_phys_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/u_phys_baseline', 10)
            self.v_physical_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/v_physical', 10)
            self.v_pred_nn_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/v_pred_nn', 10)
            # Preview topics (not consumed by robot interface)
            self.motor_cmd_str_e2e_raw_pubs[rid] = self.create_publisher(
                String, f'/robot_{rid}/motor_cmd_string_e2e_raw', 10)
            self.v_pred_nn_raw_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/v_pred_nn_raw', 10)
            # Fallback status
            self.e2e_used_fallback_pubs[rid] = self.create_publisher(
                Bool, f'/robot_{rid}/e2e_used_fallback', 10)
            self.e2e_loss0_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/e2e_loss0', 10)
            self.e2e_lossf_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/e2e_lossf', 10)
            self.e2e_improvement_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/e2e_improvement', 10)

        # Control start/stop
        self.create_subscription(Bool, '/system/start_control', self._system_cb, 10)

        # Per-robot subscriptions
        for rid in (1, 2, 3):
            # Raw data (battery, wheel speed diff) packed in string
            self.create_subscription(
                String, f'/robot_{rid}/raw_data',
                lambda m, r=rid: self._raw_cb(m, r), 10)

            # Actual speed (for training target)
            self.create_subscription(
                Float64, f'/robot_{rid}/actual_speed',
                lambda m, r=rid: self._speed_cb(m, r), 10)

            # MPC speed command → compute u (deploy) or pass-through (train)
            self.create_subscription(
                Twist, f'/robot_{rid}/cmd_vel',
                lambda m, r=rid: self._cmd_cb(m, r), 10)

        # Save dir
        self.model_dir = os.path.expanduser('~/PERL/models_e2e')
        os.makedirs(self.model_dir, exist_ok=True)
        self._load_models()

        # Status
        self.status_pub = self.create_publisher(String, '/system/learning_status', 10)
        self.get_logger().info('PERL E2E node initialized')

    # -------------------- System & IO --------------------
    def _system_cb(self, msg: Bool):
        if msg.data and not self.system_active:
            self.system_active = True
            self.learning_active = True
            self.correction_active = False
            self.start_time = time.time()
            self.get_logger().info('System started → E2E training phase')
            # Launch background training/collection thread
            t = threading.Thread(target=self._learning_loop, daemon=True)
            t.start()
        elif not msg.data and self.system_active:
            self.system_active = False
            self.learning_active = False
            self.correction_active = False
            self._save_models()
            self.get_logger().info('System stopped – models saved')

    def _raw_cb(self, msg: String, rid: int):
        try:
            entries = msg.data.strip().split(',')
            for entry in entries:
                if not entry:
                    continue
                parts = entry.strip().split(';')
                if len(parts) >= 5:
                    data_robot_id = int(parts[0])
                    expected_id = 4 if rid == 3 else rid
                    if data_robot_id == expected_id:
                        self.latest_battery[rid] = float(parts[3])
                        self.latest_speed_diff[rid] = float(parts[4])
        except Exception as e:
            self.get_logger().debug(f'raw parse err R{rid}: {e}')

    def _speed_cb(self, msg: Float64, rid: int):
        self.latest_actual_speed[rid] = float(msg.data)

    def _cmd_cb(self, msg: Twist, rid: int):
        v_cmd = float(msg.linear.x)
        self.latest_cmd_speed[rid] = v_cmd

        if not self.correction_active:
            # Training: pass-through via physical map
            u = float(np.clip(self.map_A * v_cmd + self.map_B, self.u_min, self.u_max))
            self._publish_motor_command(rid, u, v_hint=v_cmd)
            return

        # Deploy: invert E2E model to find u for desired v_cmd
        u0 = float(np.clip(self.map_A * v_cmd + self.map_B, self.u_min, self.u_max))
        u_init = self.latest_u_sent[rid] if self.latest_u_sent[rid] > 0 else u0
        u_chosen, used_fb, loss0, lossf, u_raw = self._solve_u_for_speed(rid, v_cmd, u_init, self.test_no_limits)

        # Rate-limit and clamp
        if self.test_no_limits:
            # Directly use NN u (still clamp to bounds)
            u_rl = float(np.clip(u_chosen, self.u_min, self.u_max))
        else:
            # Normal Δu rate limiting
            u_prev = self.latest_u_sent[rid]
            u_rl = float(np.clip(u_chosen, u_prev - self.u_delta_max, u_prev + self.u_delta_max))
            u_rl = float(np.clip(u_rl, self.u_min, self.u_max))
        status = {
            'used_fallback': used_fb,
            'loss0': loss0,
            'lossf': lossf,
            'u_raw': u_raw,
        }
        self._publish_motor_command(rid, u_rl, v_hint=None, status=status)  # use model v_pred inside

    # -------------------- Publish helpers --------------------
    def _publish_motor_command(self, rid: int, u: float, v_hint: float | None, status: dict | None = None):
        self.prev_u_sent[rid] = self.latest_u_sent[rid]
        self.latest_u_sent[rid] = float(u)

        # Physical inverse speed for command string consistency
        v_physical = float(np.clip((u - self.map_B) / self.map_A, 0.0, 1.0))

        # Predict speed with model if we are in correction mode; otherwise rely on pass-through hint
        v_pred = None
        if self.correction_active:
            with self.model_lock:
                try:
                    self.models[rid].eval()
                    X = self._build_X_single(rid, u)
                    with torch.no_grad():
                        v_pred_t = self.models[rid](X)
                    v_pred = float(np.clip(v_pred_t.item(), 0.0, 1.0))
                except Exception:
                    v_pred = None

        if v_pred is None:
            if v_hint is not None:
                v_pred = float(np.clip(v_hint, 0.0, 1.0))
            else:
                v_pred = v_physical

        # Baseline physical u for this cycle from latest MPC v_cmd
        u_phys_baseline = float(np.clip(self.map_A * self.latest_cmd_speed[rid] + self.map_B,
                                        self.u_min, self.u_max))

        fmt = self.robot_cmd_format[rid]
        speed_int = int(v_physical * 1000)
        motor_cmd_str = f"{fmt['prefix']}{int(u):03d}{speed_int:03d}{fmt['suffix']}"
        self.motor_cmd_str_pubs[rid].publish(String(data=motor_cmd_str))
        self.u_sent_pubs[rid].publish(Float64(data=float(u)))
        # Diagnostics for logger
        # Publish the raw NN proposal if provided; otherwise fall back to applied u
        u_raw = None
        if status is not None and 'u_raw' in status and status['u_raw'] is not None:
            try:
                u_raw = float(status['u_raw'])
            except Exception:
                u_raw = None
        # u_e2e = NN proposal (or applied if proposal unavailable)
        u_e2e_val = float(u_raw if u_raw is not None else u)
        self.u_e2e_pubs[rid].publish(Float64(data=u_e2e_val))
        # u_e2e_raw = NN proposal only (publish NaN if none)
        try:
            raw_to_pub = float(u_raw) if u_raw is not None else float('nan')
        except Exception:
            raw_to_pub = float('nan')
        self.u_e2e_raw_pubs[rid].publish(Float64(data=raw_to_pub))
        self.u_phys_pubs[rid].publish(Float64(data=float(u_phys_baseline)))
        self.v_physical_pubs[rid].publish(Float64(data=float(v_physical)))
        if v_pred is not None:
            self.v_pred_nn_pubs[rid].publish(Float64(data=float(v_pred)))
        # Fallback diagnostics
        if status is not None:
            used_fb = bool(status.get('used_fallback', False))
            loss0 = float(status.get('loss0', float('nan')))
            lossf = float(status.get('lossf', float('nan')))
            improvement = float('nan')
            if np.isfinite(loss0) and loss0 > 0 and np.isfinite(lossf):
                improvement = max(0.0, (loss0 - lossf) / loss0)
            self.e2e_used_fallback_pubs[rid].publish(Bool(data=used_fb))
            self.e2e_loss0_pubs[rid].publish(Float64(data=loss0))
            self.e2e_lossf_pubs[rid].publish(Float64(data=lossf))
            self.e2e_improvement_pubs[rid].publish(Float64(data=improvement))

            # Publish a preview motor string using the raw NN u proposal (if present)
            if 'u_raw' in status and status['u_raw'] is not None:
                try:
                    u_raw_val = float(status['u_raw'])
                    v_phys_raw = float(np.clip((u_raw_val - self.map_B) / self.map_A, 0.0, 1.0))
                    fmt = self.robot_cmd_format[rid]
                    speed_int_raw = int(v_phys_raw * 1000)
                    motor_cmd_raw = f"{fmt['prefix']}{int(u_raw_val):03d}{speed_int_raw:03d}{fmt['suffix']}"
                    self.motor_cmd_str_e2e_raw_pubs[rid].publish(String(data=motor_cmd_raw))
                    # NN-predicted speed for the raw u proposal
                    if self.correction_active:
                        with self.model_lock:
                            try:
                                self.models[rid].eval()
                                Xraw = self._build_X_single(rid, u_raw_val)
                                with torch.no_grad():
                                    v_raw_pred_t = self.models[rid](Xraw)
                                v_raw_pred = float(np.clip(v_raw_pred_t.item(), 0.0, 1.0))
                                self.v_pred_nn_raw_pubs[rid].publish(Float64(data=v_raw_pred))
                            except Exception:
                                pass
                except Exception:
                    pass

        msg = Twist()
        msg.linear.x = v_pred
        msg.angular.z = 0.0
        self.corrected_cmd_pubs[rid].publish(msg)

        # Add to buffer for online learning
        if self.learning_active:
            self._buffer_sample(rid, u, self.latest_speed_diff[rid], self.latest_battery[rid],
                                self.latest_actual_speed[rid])

    # -------------------- Learning --------------------
    def _learning_loop(self):
        # Initial delay
        time.sleep(self.startup_delay)
        self.get_logger().info('E2E data collection started')
        last_train = time.time()
        t0 = time.time()

        while self.system_active and (time.time() - t0) < self.training_duration:
            # Periodic train
            if time.time() - last_train > 1.0:
                self._train_all()
                last_train = time.time()
            time.sleep(0.1)

        # Switch to deploy with continuous learning
        if self.system_active:
            self.correction_active = True
            self.learning_active = self.continuous_learning
            if self.learning_active:
                self.get_logger().info('E2E training complete → deploy + online learning')
            else:
                self.get_logger().info('E2E training complete → deploy only')
            self._save_models()

        # Continue background training during deploy
        while self.system_active and self.learning_active:
            try:
                self._train_all()
                time.sleep(1.0)
            except Exception as e:
                self.get_logger().debug(f'Online train err: {e}')

    def _buffer_sample(self, rid: int, u: float, sdiff: float, bat: float, v_actual: float):
        u_norm = float(u) / 1000.0
        sdiff_norm = float(sdiff) / 0.6
        bat_norm = (float(bat) - 2.75) / 2.75
        self.data_buffers[rid].append({
            'u_norm': u_norm,
            'sdiff': sdiff_norm,
            'bat': bat_norm,
            'v': float(v_actual)
        })

    def _train_all(self):
        for rid in (1, 2, 3):
            self._train_model(rid)

    def _train_model(self, rid: int):
        buf = self.data_buffers[rid]
        if len(buf) < self.batch_size:
            return
        data = list(buf)
        X = torch.FloatTensor([[d['u_norm'], d['sdiff'], d['bat']] for d in data])
        y = torch.FloatTensor([[d['v']] for d in data])

        n = len(data)
        n_batches = n // self.batch_size
        total = 0.0
        with self.model_lock:
            self.models[rid].train()
            for _ in range(min(3, n_batches)):
                idx = np.random.choice(n, self.batch_size, replace=False)
                Xb, yb = X[idx], y[idx]
                self.optimizers[rid].zero_grad()
                v_hat = self.models[rid](Xb)
                loss = nn.SmoothL1Loss()(v_hat, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.models[rid].parameters(), max_norm=1.0)
                self.optimizers[rid].step()
                total += float(loss.item())
        if n_batches > 0:
            self.get_logger().debug(f'[E2E] R{rid} train loss={total/min(3,n_batches):.6f} buf={len(buf)}')

    # -------------------- Inversion --------------------
    def _build_X_single(self, rid: int, u: float) -> torch.Tensor:
        u_norm = float(u) / 1000.0
        sdiff_norm = self.latest_speed_diff[rid] / 0.6
        bat_norm = (self.latest_battery[rid] - 2.75) / 2.75
        return torch.FloatTensor([[u_norm, sdiff_norm, bat_norm]])

    def _solve_u_for_speed(self, rid: int, v_target: float, u_init: float, test_no_limits: bool = False):
        """Invert model by minimizing (v_hat(u) - v_target)^2 with a few grad steps.
        Keeps autograd connection from u → v_hat by constructing X from u directly.
        """
        with self.model_lock:
            model = self.models[rid]
            model.eval()

            # Baseline physical command for trust-region fallback
            u_phys = float(np.clip(self.map_A * float(v_target) + self.map_B, self.u_min, self.u_max))

            # Build constants once
            sdiff_norm = self.latest_speed_diff[rid] / 0.6
            bat_norm = (self.latest_battery[rid] - 2.75) / 2.75
            sdiff_t = torch.tensor([sdiff_norm], dtype=torch.float32)
            bat_t = torch.tensor([bat_norm], dtype=torch.float32)

            # Evaluate initial loss at u_init
            u0 = torch.tensor([u_init], dtype=torch.float32, requires_grad=True)
            with torch.no_grad():
                X0 = torch.stack([u0 / 1000.0, sdiff_t, bat_t], dim=1)
                v0 = model(X0)
                loss0 = float(0.5 * (v0 - v_target) ** 2)

            # Optimize u via bisection (robust monotone root-finding)
            def f_of(u_scalar: float) -> float:
                Xloc = torch.stack([
                    torch.tensor([u_scalar/1000.0], dtype=torch.float32),
                    sdiff_t, bat_t
                ], dim=1)
                with torch.no_grad():
                    vloc = model(Xloc)
                return float(vloc.item())

            lo, hi = float(self.u_min), float(self.u_max)
            v_lo, v_hi = f_of(lo), f_of(hi)
            # Handle NaNs by defaulting to physical baseline
            if not np.isfinite(v_lo):
                v_lo = 0.0
            if not np.isfinite(v_hi):
                v_hi = 1.0

            # If target is outside model range, pick closest end
            u_star = None
            if (v_lo <= v_hi and (v_target <= v_lo or v_target >= v_hi)) or \
               (v_hi < v_lo and (v_target >= v_lo or v_target <= v_hi)):
                # Choose end that minimizes absolute error
                err_lo = abs(v_lo - v_target)
                err_hi = abs(v_hi - v_target)
                u_star = lo if err_lo <= err_hi else hi
                v_star = v_lo if err_lo <= err_hi else v_hi
            else:
                # Bisection within [lo,hi]
                increasing = v_hi > v_lo
                u_l, u_h = lo, hi
                v_l, v_h = v_lo, v_hi
                u_mid, v_mid = None, None
                for _ in range(25):
                    u_mid = 0.5 * (u_l + u_h)
                    v_mid = f_of(u_mid)
                    if not np.isfinite(v_mid):
                        # fallback to shrinking toward physical baseline
                        u_mid = np.clip(u_init, self.u_min, self.u_max)
                        v_mid = f_of(u_mid)
                    # check convergence in speed
                    if abs(v_mid - v_target) < 0.005 or abs(u_h - u_l) < 1e-3:
                        break
                    if increasing:
                        if v_mid >= v_target:
                            u_h, v_h = u_mid, v_mid
                        else:
                            u_l, v_l = u_mid, v_mid
                    else:
                        if v_mid <= v_target:
                            u_h, v_h = u_mid, v_mid
                        else:
                            u_l, v_l = u_mid, v_mid
                u_star = float(np.clip(u_mid if u_mid is not None else u_init, self.u_min, self.u_max))
                v_star = float(v_mid if v_mid is not None else f_of(u_star))

            # Predicted final loss for acceptance metric
            lossf = float(0.5 * (v_star - v_target) ** 2)

            u_proposed = float(u_star)
            # In test_no_limits mode, always use NN proposal
            if test_no_limits:
                used_fb = False
                return u_proposed, used_fb, loss0, lossf, u_proposed

            used_fb = False
            if not np.isfinite(lossf) or lossf >= 0.9 * loss0:
                used_fb = True
                return u_phys, used_fb, loss0, lossf, u_proposed
            return u_proposed, used_fb, loss0, lossf, u_proposed

    # -------------------- Persistence --------------------
    def _save_models(self):
        for rid in (1, 2, 3):
            path = os.path.join(self.model_dir, f'robot_{rid}_e2e.pth')
            torch.save({
                'state_dict': self.models[rid].state_dict(),
                'opt_state': self.optimizers[rid].state_dict(),
                'buffer_len': len(self.data_buffers[rid]),
            }, path)
            self.get_logger().info(f'[E2E] saved R{rid} → {path}')

    def _load_models(self):
        for rid in (1, 2, 3):
            path = os.path.join(self.model_dir, f'robot_{rid}_e2e.pth')
            if os.path.exists(path):
                ckpt = torch.load(path)
                try:
                    self.models[rid].load_state_dict(ckpt['state_dict'])
                    self.optimizers[rid].load_state_dict(ckpt['opt_state'])
                    self.get_logger().info(f'[E2E] loaded R{rid} from {path}')
                except Exception as e:
                    self.get_logger().warn(f'[E2E] load failed R{rid}: {e}')

    # -------------------- Motor map --------------------
    def _load_motor_map(self):
        # Use the same config path as other nodes
        import yaml
        try:
            cfg = os.path.expanduser('~/PERL/src/multi_robot_controller/config/robot_params.yaml')
            with open(cfg, 'r') as f:
                y = yaml.safe_load(f)
            mm = y.get('control', {}).get('motor_map', {})
            # Load B from config but override A to 500 to match current system tuning
            self.map_B = float(mm.get('B', 10.0))
            self.map_A = 500.0
        except Exception as e:
            self.get_logger().warn(f'Config load failed, using defaults; overriding A=500: {e}')
            self.map_A = 500.0
            self.map_B = 10.0


def main():
    rclpy.init()
    node = PERLE2ENode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node._save_models()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
