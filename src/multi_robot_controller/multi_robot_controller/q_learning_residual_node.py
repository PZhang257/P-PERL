#!/usr/bin/env python3
"""
Q-Learning Residual Control Node

Adds a new residual learning node that uses tabular Q-learning to choose a
motor residual correction u_res (in motor units) to add to the physical model
baseline u = A*v + B. This node does not modify other nodes; it exposes the
same corrected command topics as the PERL nodes and reuses PERLNode utilities
for dv/du mapping, publishers, and status.

State (discrete bins):
  - v_residual_norm = (v_actual - v_cmd) / 0.15  → 9 bins
  - cmd_speed_norm  = v_cmd / 1.0                → 5 bins
  - battery_norm    = (battery - 2.75)/2.75      → 3 bins

Actions (motor residual in U units):
  [-30, -15, -7, 0, +7, +15, +30]

Reward (per step):
  r = - |v_cmd - v_actual| - 0.0005 * |u_res|
Optionally, a small improvement bonus could be added via previous error delta.

Persistence:
  Saves one Q-table per robot under ~/PERL/models_q_learning/ as pickle.
"""
import os
import time
import pickle
from collections import defaultdict

import numpy as np
import torch

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String
from geometry_msgs.msg import Twist

from .residual_learning_node_motor_cmd import PERLNode


class QLearningResidualNode(PERLNode):
    def __init__(self):
        super().__init__()

        # Make correction active quickly; we don't run the PERL batch training
        self.startup_delay = 2.0
        self.training_duration = 0.1
        self.continuous_learning = True

        # Align physical baseline with dual-head settings so pass-through matches
        # the proven map that moves the robots reliably.
        self.map_A = 500.0
        self.local_models = {
            rid: self.local_models[rid].__class__(default_slope=1.0 / self.map_A)
            for rid in [1, 2, 3]
        }

        # Toggle for using dv/du inside this Q-learning node
        # Default: do NOT use dv/du (pure physical inverse for serialization/logging)
        p = self.declare_parameter('use_dvdu', False)
        self.use_dvdu = bool(p.value)

        # Q-learning hyperparameters
        self.q_alpha = 0.2        # learning rate
        self.q_gamma = 0.90       # discount factor
        self.epsilon_start = 0.25
        self.epsilon_end = 0.02
        self.epsilon_decay_steps = 5000
        self._total_steps = 0

        # Pretrain schedule (scaled on‑policy) to mirror two‑head PERL timing
        # During pretrain, residual actions are scaled down to reduce plant impact.
        self.pretrain_duration_s = 110.0
        self.pretrain_action_scale = 0.2
        self.pretraining = False
        self._pretrain_end_t = None

        # Discrete action set (U units)
        # Updated per request
        self.actions = np.array([
            -40.0, -20.0, 0.0, 20.0, 40.0, 60.0, 80.0,
            100.0, 120.0, 140.0, 160.0, 180.0, 200.0
        ], dtype=float)
        # Larger actions require a higher per-step rate limit for meaningful effect
        self.res_delta_max = 40.0
        self.ui_max = 60.0  # reuse integral publisher semantic (not used here)

        # Per-robot Q tables and last transitions
        self.q_tables = {1: defaultdict(lambda: np.zeros(len(self.actions), dtype=float)),
                         2: defaultdict(lambda: np.zeros(len(self.actions), dtype=float)),
                         3: defaultdict(lambda: np.zeros(len(self.actions), dtype=float))}
        self.last_state = {1: None, 2: None, 3: None}
        self.last_action = {1: None, 2: None, 3: None}
        self.prev_res = {1: 0.0, 2: 0.0, 3: 0.0}

        # Model dir for Q tables
        self.q_dir = os.path.expanduser('~/PERL/models_q_learning')
        os.makedirs(self.q_dir, exist_ok=True)
        self._load_q_tables()

        mode = 'dv/du-enabled' if self.use_dvdu else 'no-dv/du (physical-inverse)'
        self.get_logger().info(
            f'Q-Learning Residual node initialized [{mode}] with physical map u = {self.map_A}*v + {self.map_B}'
        )

    # Override learning loop: pretrain for a fixed duration, then full control
    def learning_loop(self):
        time.sleep(self.startup_delay)
        if not self.system_active:
            return
        # Start PRETRAIN: pass-through physical model (no residual)
        # Keep learning_active True so we can optionally log/learn, but do not
        # apply residual during pretrain to ensure robots move with MPC + physical model.
        self.learning_active = True
        self.correction_active = False
        self.pretraining = True
        self._pretrain_end_t = time.time() + self.pretrain_duration_s
        self.get_logger().info(
            f'Q-learning residual: PRETRAIN pass-through for {self.pretrain_duration_s:.0f}s '
            f'(MPC + physical model only)'
        )
        # Keep running until system stops; switch to full control after pretrain
        try:
            while self.system_active:
                if self.pretraining and time.time() >= (self._pretrain_end_t or 0):
                    self.pretraining = False
                    # Enable residual application after pretrain window
                    self.correction_active = True
                    self.get_logger().info('Q-learning residual: pretrain complete → FULL control')
                time.sleep(0.2)
        except Exception:
            pass

    # State discretization helpers
    def _bin(self, x, edges):
        # returns index in [0, len(edges)] with edges as split points
        return int(np.digitize([x], edges)[0])

    def _state_tuple(self, rid, v_cmd, v_actual, battery):
        v_residual_norm = (float(v_actual) - float(v_cmd)) / 0.15
        cmd_speed_norm = float(v_cmd) / 1.0
        battery_norm = (float(battery) - 2.75) / 2.75
        # bins
        i_v = self._bin(v_residual_norm, np.linspace(-1.5, 1.5, 8))  # 9 bins
        i_cmd = self._bin(cmd_speed_norm, np.linspace(0.0, 1.0, 4))   # 5 bins
        i_bat = self._bin(battery_norm, np.linspace(-0.3, 0.3, 2))    # 3 bins
        return (i_v, i_cmd, i_bat)

    def _epsilon(self):
        t = self._total_steps
        if t >= self.epsilon_decay_steps:
            return self.epsilon_end
        frac = t / max(1, self.epsilon_decay_steps)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * frac

    def _choose_action(self, rid, s):
        eps = self._epsilon()
        if np.random.rand() < eps:
            return int(np.random.randint(0, len(self.actions)))
        q = self.q_tables[rid][s]
        return int(np.argmax(q))

    def _reward(self, v_cmd, v_actual, u_res):
        err = abs(float(v_cmd) - float(v_actual))
        return -err - 0.0005 * abs(float(u_res))

    def _q_update(self, rid, s, a, r, s_next):
        q = self.q_tables[rid]
        q_sa = q[s][a]
        td_target = r + self.q_gamma * np.max(q[s_next])
        q[s][a] = (1.0 - self.q_alpha) * q_sa + self.q_alpha * td_target

    # Main correction path (called from PERL cmd_callback when correction_active)
    def apply_perl_correction(self, robot_id, cmd_speed):
        try:
            v_actual = self.get_synchronized_speed(robot_id, window_ms=10)
            battery = self.latest_battery[robot_id]

            # Build current state and choose action
            s = self._state_tuple(robot_id, cmd_speed, v_actual, battery)
            a_idx = self._choose_action(robot_id, s)
            u_res = float(self.actions[a_idx])
            # During pretrain we are pass-through; this path is only active when
            # correction_active=True. (Kept scale in case of future on-policy mode.)
            if self.pretraining:
                u_res *= float(self.pretrain_action_scale)
            # Rate-limit residual
            u_res = float(np.clip(u_res,
                                  self.prev_res[robot_id] - self.res_delta_max,
                                  self.prev_res[robot_id] + self.res_delta_max))
            self.prev_res[robot_id] = u_res

            # Baseline physical model
            u_physical = self.map_A * cmd_speed + self.map_B
            u_motor = float(np.clip(u_physical + u_res, 0.0, 999.0))
            self.latest_u_sent[robot_id] = u_motor
            self.curr_u_for_slope[robot_id] = u_motor

            # Predict speed for serialization
            if self.use_dvdu:
                raw_slope = self.local_models[robot_id].get_slope(cmd_speed, battery)
                mapped = self.map_dv_du_to_target_range(raw_slope)
                final_slope = mapped + self.dv_du_robot_offsets[robot_id]
                if final_slope > 1e-6:
                    speed_from_motor = float(np.clip(u_motor * final_slope, 0.0, 1.0))
                else:
                    speed_from_motor = float(np.clip((u_motor - self.map_B) / self.map_A, 0.0, 1.0))
            else:
                # Use physical inverse without dv/du
                speed_from_motor = float(np.clip((u_motor - self.map_B) / self.map_A, 0.0, 1.0))

            # Publish outputs
            fmt = self.robot_cmd_format[robot_id]
            speed_int = int(speed_from_motor * 1000)
            motor_cmd_str = f"{fmt['prefix']}{int(u_motor):03d}{speed_int:03d}{fmt['suffix']}"
            self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))

            corrected_msg = Twist()
            corrected_msg.linear.x = speed_from_motor
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)

            # Diagnostics: publish chosen residual as total correction
            self.v_residual_pubs[robot_id].publish(Float64(data=float(u_res)))

            # Targets for logging (keep topics; avoid dv/du if disabled)
            if self.use_dvdu:
                raw_slope_t = self.local_models[robot_id].get_slope(v_actual, battery)
                mapped_t = self.map_dv_du_to_target_range(raw_slope_t)
                final_slope_t = mapped_t + self.dv_du_robot_offsets[robot_id]
                if final_slope_t > 1e-6:
                    u_ideal_now = cmd_speed / final_slope_t
                else:
                    u_ideal_now = u_physical
                target_residual_now = u_ideal_now - u_physical
            else:
                # Without dv/du, log neutral targets aligned to physical model
                u_ideal_now = u_physical
                target_residual_now = 0.0
            self.target_residual_pubs[robot_id].publish(Float64(data=float(target_residual_now)))
            self.u_ideal_pubs[robot_id].publish(Float64(data=float(u_ideal_now)))
            self.u_sent_pubs[robot_id].publish(Float64(data=float(u_physical)))

            # Q-learning update using last transition
            # Read next observation for reward (use current v_actual as next) and update
            if self.last_state[robot_id] is not None and self.last_action[robot_id] is not None:
                s_prev = self.last_state[robot_id]
                a_prev = self.last_action[robot_id]
                r = self._reward(cmd_speed, v_actual, self.actions[a_prev])
                s_next = s
                self._q_update(robot_id, s_prev, a_prev, r, s_next)

            # Cache current transition for next step
            self.last_state[robot_id] = s
            self.last_action[robot_id] = a_idx
            self._total_steps += 1

            # Publish dv/du and inverse (nominal if disabled)
            if self.use_dvdu:
                raw_slope2 = self.local_models[robot_id].get_slope(self.latest_cmd_speed[robot_id], self.latest_battery[robot_id])
                mapped2 = self.map_dv_du_to_target_range(raw_slope2)
                final_slope2 = mapped2 + self.dv_du_robot_offsets[robot_id]
                self.dv_du_pubs[robot_id].publish(Float64(data=float(final_slope2)))
                if final_slope2 > 1e-6:
                    self.du_dv_pubs[robot_id].publish(Float64(data=float(1.0 / final_slope2)))
            else:
                nominal = 1.0 / max(self.map_A, 1e-6)
                self.dv_du_pubs[robot_id].publish(Float64(data=float(nominal)))
                self.du_dv_pubs[robot_id].publish(Float64(data=float(self.map_A)))

        except Exception as e:
            self.get_logger().error(f'Q-learning apply error: {e}')
            # Fallback to physical model pass-through
            motor_cmd = float(np.clip(self.map_A * cmd_speed + self.map_B, 0.0, 999.0))
            self.latest_u_sent[robot_id] = motor_cmd
            self.curr_u_for_slope[robot_id] = motor_cmd
            corrected_msg = Twist()
            corrected_msg.linear.x = cmd_speed
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)

    # Explicit cmd handler to guarantee pass-through during pretrain
    def cmd_callback(self, msg, robot_id):
        cmd_speed = float(msg.linear.x)
        self.latest_cmd_speed[robot_id] = cmd_speed

        # Update dv/du synchronized (allowed even in pretrain for stats)
        try:
            self.update_dv_du_mpc_synchronized(robot_id)
        except Exception:
            pass

        if self.correction_active:
            # Use learned residual policy
            return self.apply_perl_correction(robot_id, cmd_speed)

        # PRETRAIN PASS-THROUGH: MPC + physical model only
        u_physical = float(np.clip(self.map_A * cmd_speed + self.map_B, 0.0, 999.0))
        self.latest_u_sent[robot_id] = u_physical
        self.curr_u_for_slope[robot_id] = u_physical

        # Serialize speed for motor string
        if self.use_dvdu:
            battery = self.latest_battery[robot_id]
            raw_slope = self.local_models[robot_id].get_slope(cmd_speed, battery)
            mapped = self.map_dv_du_to_target_range(raw_slope)
            final_slope = mapped + self.dv_du_robot_offsets[robot_id]
            if final_slope > 1e-6:
                speed_from_motor = float(np.clip(u_physical * final_slope, 0.0, 1.0))
            else:
                speed_from_motor = float(np.clip((u_physical - self.map_B) / self.map_A, 0.0, 1.0))
        else:
            speed_from_motor = float(np.clip((u_physical - self.map_B) / self.map_A, 0.0, 1.0))

        fmt = self.robot_cmd_format[robot_id]
        speed_int = int(speed_from_motor * 1000)
        motor_cmd_str = f"{fmt['prefix']}{int(u_physical):03d}{speed_int:03d}{fmt['suffix']}"
        self.motor_cmd_str_pubs[robot_id].publish(String(data=motor_cmd_str))

        corrected_msg = Twist()
        corrected_msg.linear.x = speed_from_motor
        corrected_msg.angular.z = 0.0
        self.corrected_cmd_pubs[robot_id].publish(corrected_msg)

        # Publish zero residual prediction during pretrain
        try:
            self.v_residual_pubs[robot_id].publish(Float64(data=0.0))
        except Exception:
            pass

    # Persistence helpers
    def _q_path(self, rid):
        return os.path.join(self.q_dir, f'robot_{rid}_q_table.pkl')

    def _load_q_tables(self):
        for rid in [1, 2, 3]:
            p = self._q_path(rid)
            if os.path.exists(p):
                try:
                    with open(p, 'rb') as f:
                        data = pickle.load(f)
                    # Restore with migration to current action dimension
                    d = defaultdict(lambda: np.zeros(len(self.actions), dtype=float))
                    migrated = 0
                    for s, arr in dict(data).items():
                        arr_np = np.asarray(arr, dtype=float)
                        if arr_np.shape[0] != len(self.actions):
                            new_arr = np.zeros(len(self.actions), dtype=float)
                            n = min(arr_np.shape[0], new_arr.shape[0])
                            new_arr[:n] = arr_np[:n]
                            d[s] = new_arr
                            migrated += 1
                        else:
                            d[s] = arr_np
                    self.q_tables[rid] = d
                    info = f'[Q] Loaded table for R{rid}: {len(d)} states'
                    if migrated:
                        info += f' (migrated {migrated} to {len(self.actions)} actions)'
                    self.get_logger().info(info)
                except Exception as e:
                    self.get_logger().warn(f'[Q] Could not load R{rid} table: {e}')

    def save_models(self):
        # Save Q tables and inherited dv/du grids
        for rid in [1, 2, 3]:
            try:
                p = self._q_path(rid)
                # dump plain dict for pickle compactness
                plain = dict(self.q_tables[rid])
                with open(p, 'wb') as f:
                    pickle.dump(plain, f)
            except Exception as e:
                self.get_logger().warn(f'[Q] Failed to save R{rid} Q-table: {e}')
        # Also save dv/du grids via base save if available
        self.get_logger().info('[Q] Saved Q-tables')


def main():
    rclpy.init()
    node = QLearningResidualNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_models()
        node.destroy_node()
        # Guard against double shutdown under launch SIGINT
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == '__main__':
    main()
