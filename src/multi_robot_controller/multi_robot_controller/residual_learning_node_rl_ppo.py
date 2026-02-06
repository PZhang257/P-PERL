#!/usr/bin/env python3
"""
Residual Learning Node - PPO (continuous action)

Trains a continuous residual motor correction u_res (U units) using PPO to
minimize V-space tracking error, while keeping strong safety rails and using
PERLNode plumbing. Mirrors the dual-head timing:
  - Pretrain (110s): pass-through (MPC + physical model only), actor is warmed
    via supervised learning on residual target u_ideal - u_phys using dv/du.
  - Online: enable PPO; actor outputs u_res, clamped and rate-limited; critic
    estimates V(s); update with clipped PPO on short rollouts.

Inputs (5 features):
  [v_residual_norm, speed_diff, battery, cmd_speed_norm, I_norm]

Topics/logging are kept identical to PERL nodes.
"""
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.distributions as D

import rclpy
from std_msgs.msg import Float64, String
from geometry_msgs.msg import Twist

from .residual_learning_node_motor_cmd import PERLNode, LocalLinearizationModel


class Actor(nn.Module):
    def __init__(self, input_dim=5, hidden=32, action_max=200.0):
        super().__init__()
        self.action_max = float(action_max)
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.mu = nn.Linear(hidden, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)
        # log_std as a parameter for 1D action
        self.log_std = nn.Parameter(torch.tensor(-0.5))  # ~0.6 std initially

    def forward(self, x):
        z = self.relu(self.fc1(x))
        z = self.dropout(z)
        z = self.relu(self.fc2(z))
        mu = torch.tanh(self.mu(z)) * self.action_max  # [-A, A]
        std = torch.exp(self.log_std).expand_as(mu)
        return mu, std


class Critic(nn.Module):
    def __init__(self, input_dim=5, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        z = self.relu(self.fc1(x))
        z = self.dropout(z)
        z = self.relu(self.fc2(z))
        return self.v(z)


class PPOResidualNode(PERLNode):
    def __init__(self):
        super().__init__()

        # Align physical baseline with dual-head node so pass-through moves reliably
        self.map_A = 500.0
        self.local_models = {
            rid: LocalLinearizationModel(default_slope=1.0 / self.map_A)
            for rid in [1, 2, 3]
        }

        # Timings
        self.startup_delay = 2.0
        self.training_duration = 110.0  # pretrain duration

        # dv/du use (needed for supervised warm start)
        p = self.declare_parameter('use_dvdu', True)
        self.use_dvdu = bool(p.value)

        # Action constraints
        self.action_max = 200.0
        self.res_delta_max = 40.0
        self.prev_res = {1: 0.0, 2: 0.0, 3: 0.0}

        # PPO hyperparameters
        self.lr_actor = 3e-4
        self.lr_critic = 5e-4
        self.clip_eps = 0.2
        self.gamma = 0.98
        self.gae_lambda = 0.95
        self.rollout_len = 50  # ~5s at 10Hz
        self.ppo_epochs = 4
        self.minibatch_frac = 1.0  # full batch (tiny rollout)

        # Loss weights
        self.r_act = 5e-4   # |u_res| penalty
        self.r_du = 2e-4    # |Δu_res| penalty

        # Models per robot
        self.actors = {rid: Actor(action_max=self.action_max) for rid in [1, 2, 3]}
        self.critics = {rid: Critic() for rid in [1, 2, 3]}
        self.opt_actor = {rid: optim.Adam(self.actors[rid].parameters(), lr=self.lr_actor)
                          for rid in [1, 2, 3]}
        self.opt_critic = {rid: optim.Adam(self.critics[rid].parameters(), lr=self.lr_critic)
                           for rid in [1, 2, 3]}

        # Rollout buffers per robot
        self.buf = {
            rid: dict(s=[], a=[], logp=[], r=[], v=[], done=[])
            for rid in [1, 2, 3]
        }
        self.steps_since_update = {1: 0, 2: 0, 3: 0}

        # Warm-start buffer for supervised pretrain
        self.pretrain_data = {rid: deque(maxlen=5000) for rid in [1, 2, 3]}

        self.get_logger().info(
            f'PPO residual node initialized (pretrain {self.training_duration:.0f}s, dv/du={self.use_dvdu}) '
            f'with physical map u = {self.map_A}*v + {self.map_B}'
        )

    # ------------------------ Features ------------------------ #
    def _features(self, rid, v_cmd, v_actual):
        v_residual = v_actual - v_cmd
        v_residual_norm = v_residual / 0.15
        speed_diff_norm = self.latest_speed_diff[rid] / 0.6
        battery_norm = (self.latest_battery[rid] - 2.75) / 2.75
        cmd_speed_norm = v_cmd / 1.0
        I_norm = self.v_error_integral[rid] / max(self.integral_max, 1e-6)
        return np.array([v_residual_norm, speed_diff_norm, battery_norm,
                         cmd_speed_norm, I_norm], dtype=np.float32)

    def _tensor(self, arr):
        return torch.as_tensor(arr, dtype=torch.float32)

    # ------------------------ Learning loop ------------------------ #
    def learning_loop(self):
        # Wait for startup and then perform pass-through pretrain
        time.sleep(self.startup_delay)
        if not self.system_active:
            return

        self.learning_active = True
        self.correction_active = False  # pass-through during pretrain
        self.get_logger().info(f'PPO residual: PRETRAIN (pass-through) for {self.training_duration:.0f}s')

        t_end = time.time() + self.training_duration
        while self.system_active and time.time() < t_end:
            # Collect supervised pairs from current stream
            for rid in [1, 2, 3]:
                v_cmd = self.latest_cmd_speed[rid]
                v_actual = self.latest_actual_speed[rid]
                if v_cmd <= 0.01 or v_actual <= 0.0:
                    continue
                u_sent = self.map_A * v_cmd + self.map_B
                if self.use_dvdu:
                    raw = self.local_models[rid].get_slope(v_actual, self.latest_battery[rid])
                    mapped = self.map_dv_du_to_target_range(raw)
                    slope = mapped + self.dv_du_robot_offsets[rid]
                    u_ideal = v_cmd / slope if slope > 1e-6 else u_sent
                else:
                    u_ideal = u_sent
                target_residual = u_ideal - u_sent
                s = self._features(rid, v_cmd, v_actual)
                self.pretrain_data[rid].append((s, np.array([target_residual], dtype=np.float32)))
            # Periodic supervised update
            for rid in [1, 2, 3]:
                if len(self.pretrain_data[rid]) >= 128:
                    batch = list(self.pretrain_data[rid])
                    idx = np.random.choice(len(batch), 64, replace=False)
                    sb = self._tensor(np.stack([batch[i][0] for i in idx]))
                    yb = self._tensor(np.stack([batch[i][1] for i in idx]))
                    mu, std = self.actors[rid](sb)
                    # minimize squared error between mu and target residual
                    loss = nn.SmoothL1Loss()(mu, yb)
                    self.opt_actor[rid].zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.actors[rid].parameters(), 1.0)
                    self.opt_actor[rid].step()
            time.sleep(0.1)

        # Enable PPO residual application
        self.correction_active = True
        self.get_logger().info('PPO residual: pretrain complete → FULL control')
        # Keep alive
        while self.system_active:
            time.sleep(0.2)

    # ------------------------ PPO update ------------------------ #
    def _store_step(self, rid, s, a, logp, r, v, done):
        b = self.buf[rid]
        b['s'].append(s)
        b['a'].append(a)
        b['logp'].append(logp)
        b['r'].append(r)
        b['v'].append(v)
        b['done'].append(done)
        self.steps_since_update[rid] += 1
        if self.steps_since_update[rid] >= self.rollout_len:
            self._ppo_update(rid)
            self.steps_since_update[rid] = 0
            self.buf[rid] = {k: [] for k in b}

    def _ppo_update(self, rid):
        b = self.buf[rid]
        if not b['s']:
            return
        s = self._tensor(np.stack(b['s']))
        a = self._tensor(np.stack(b['a']))
        old_logp = self._tensor(np.stack(b['logp']))
        r = self._tensor(np.stack(b['r']))
        v = self._tensor(np.stack(b['v']))
        done = self._tensor(np.stack(b['done']))

        # GAE-Lambda advantages
        adv = torch.zeros_like(r)
        gae = 0.0
        with torch.no_grad():
            v_next = self.critics[rid](s[-1:])
        for t in reversed(range(len(r))):
            vn = v_next if t == len(r) - 1 else v[t+1:t+2]
            delta = r[t:t+1] + self.gamma * vn * (1.0 - done[t:t+1]) - v[t:t+1]
            gae = float(delta) + self.gamma * self.gae_lambda * gae * float(1.0 - done[t])
            adv[t] = gae
        ret = adv + v.squeeze(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO epochs
        for _ in range(self.ppo_epochs):
            mu, std = self.actors[rid](s)
            dist = D.Normal(mu, std)
            new_logp = dist.log_prob(a).detach().squeeze(-1)
            # Re-compute logprob without detach for gradient
            new_logp_grad = dist.log_prob(a).squeeze(-1)
            ratio = torch.exp(new_logp_grad - old_logp)
            surr1 = ratio * adv
            surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv
            actor_loss = -torch.min(surr1, surr2).mean()

            v_pred = self.critics[rid](s).squeeze(-1)
            critic_loss = nn.MSELoss()(v_pred, ret)

            self.opt_actor[rid].zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actors[rid].parameters(), 1.0)
            self.opt_actor[rid].step()

            self.opt_critic[rid].zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critics[rid].parameters(), 1.0)
            self.opt_critic[rid].step()

    # ------------------------ Control path ------------------------ #
    def apply_perl_correction(self, robot_id, cmd_speed):
        try:
            # Features
            v_actual = self.get_synchronized_speed(robot_id, window_ms=10)
            s_np = self._features(robot_id, cmd_speed, v_actual)
            s = self._tensor(s_np).unsqueeze(0)

            # Actor sample and logprob
            mu, std = self.actors[robot_id](s)
            dist = D.Normal(mu, std)
            a = dist.sample()
            logp = dist.log_prob(a).squeeze(-1).detach().cpu().numpy()[0]
            u_res = float(a.detach().cpu().numpy()[0])

            # Rate limit and clamp
            u_res = float(np.clip(u_res,
                                  self.prev_res[robot_id] - self.res_delta_max,
                                  self.prev_res[robot_id] + self.res_delta_max))
            self.prev_res[robot_id] = u_res

            # Physical model
            u_physical = self.map_A * cmd_speed + self.map_B
            u_motor = float(np.clip(u_physical + u_res, 0.0, 999.0))
            self.latest_u_sent[robot_id] = u_motor
            self.curr_u_for_slope[robot_id] = u_motor

            # Serialize speed for motor string (dv/du mapping)
            raw_slope = self.local_models[robot_id].get_slope(cmd_speed, self.latest_battery[robot_id])
            mapped = self.map_dv_du_to_target_range(raw_slope)
            final_slope = mapped + self.dv_du_robot_offsets[robot_id]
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

            # Reward and value for PPO storage
            v_err = abs(float(cmd_speed) - float(v_actual))
            r = -v_err - self.r_act * abs(u_res) - self.r_du * abs(u_res - self.prev_res[robot_id])
            with torch.no_grad():
                v_pred = self.critics[robot_id](s).item()
            self._store_step(robot_id, s_np, np.array([u_res], dtype=np.float32), logp, r, v_pred, 0.0)

            # Diagnostics targets
            raw_t = self.local_models[robot_id].get_slope(v_actual, self.latest_battery[robot_id])
            mapped_t = self.map_dv_du_to_target_range(raw_t)
            final_slope_t = mapped_t + self.dv_du_robot_offsets[robot_id]
            if final_slope_t > 1e-6:
                u_ideal_now = cmd_speed / final_slope_t
            else:
                u_ideal_now = u_physical
            target_residual_now = u_ideal_now - u_physical
            self.target_residual_pubs[robot_id].publish(Float64(data=float(target_residual_now)))
            self.u_ideal_pubs[robot_id].publish(Float64(data=float(u_ideal_now)))
            self.u_sent_pubs[robot_id].publish(Float64(data=float(u_physical)))

        except Exception as e:
            self.get_logger().error(f'PPO apply error: {e}')
            motor_cmd = float(np.clip(self.map_A * cmd_speed + self.map_B, 0.0, 999.0))
            self.latest_u_sent[robot_id] = motor_cmd
            self.curr_u_for_slope[robot_id] = motor_cmd
            corrected_msg = Twist()
            corrected_msg.linear.x = cmd_speed
            corrected_msg.angular.z = 0.0
            self.corrected_cmd_pubs[robot_id].publish(corrected_msg)


def main():
    rclpy.init()
    node = PPOResidualNode()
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

