#!/usr/bin/env python3
import os
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String, Bool
from geometry_msgs.msg import Twist


class PolicyNN(nn.Module):
    def __init__(self, input_dim=5, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        z = self.act(self.fc1(x))
        z = self.drop(z)
        z = self.act(self.fc2(z))
        z = self.drop(z)
        return self.out(z)


class ForwardNN(nn.Module):
    def __init__(self, input_dim=4, hidden=32):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        z = self.act(self.fc1(x))
        z = self.drop(z)
        z = self.act(self.fc2(z))
        z = self.drop(z)
        return self.out(z)


class PerfResidualNode(Node):
    def __init__(self):
        super().__init__('perl_residual_perf_node')

        self.map_A = 630.0
        self.map_B = 10.0
        self.warmup_time = 10.0
        self.pretrain_duration = 100.0  # additional data collection + shadow training
        self.alpha = 0.0
        self.alpha_step = 0.2
        self.alpha_max = 1.0
        self.res_max = 300.0  # increased absolute residual authority
        self.res_delta_max = 300.0  # increased authority per cycle
        self.dt = 0.1

        self.system_active = False
        self.start_time = None

        self.latest_cmd = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_speed = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_speed = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_batt = {1: 5.0, 2: 5.0, 3: 5.0}
        self.latest_diff = {1: 0.0, 2: 0.0, 3: 0.0}
        self.prev_u_res = {1: 0.0, 2: 0.0, 3: 0.0}

        self.corrected_cmd_pubs = {}
        self.motor_cmd_str_pubs = {}
        self.u_sent_pubs = {}
        for rid in [1, 2, 3]:
            self.corrected_cmd_pubs[rid] = self.create_publisher(
                Twist, f'/robot_{rid}/corrected_cmd_vel', 10)
            self.motor_cmd_str_pubs[rid] = self.create_publisher(
                String, f'/robot_{rid}/motor_cmd_string', 10)
            self.u_sent_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/u_sent', 10)

        self.create_subscription(Bool, '/system/start_control', self._sys_cb, 10)
        for rid in [1, 2, 3]:
            self.create_subscription(Twist, f'/robot_{rid}/cmd_vel',
                                     lambda m, r=rid: self._cmd_cb(m, r), 10)
            self.create_subscription(Float64, f'/robot_{rid}/actual_speed',
                                     lambda m, r=rid: self._spd_cb(m, r), 10)
            self.create_subscription(String, f'/robot_{rid}/raw_data',
                                     lambda m, r=rid: self._raw_cb(m, r), 10)

        self.models = {
            1: {'pi': PolicyNN(), 'fwd': ForwardNN()},
            2: {'pi': PolicyNN(), 'fwd': ForwardNN()},
            3: {'pi': PolicyNN(), 'fwd': ForwardNN()},
        }
        self.opt_pi = {rid: optim.Adam(self.models[rid]['pi'].parameters(), lr=1e-3)
                       for rid in [1, 2, 3]}
        self.opt_f = {rid: optim.Adam(self.models[rid]['fwd'].parameters(), lr=1e-3)
                      for rid in [1, 2, 3]}

        self.buf = {rid: deque(maxlen=4000) for rid in [1, 2, 3]}

        self.train_timer = self.create_timer(1.0, self._train_step)

    def _sys_cb(self, msg: Bool):
        if msg.data and not self.system_active:
            self.system_active = True
            self.start_time = time.time()
            self.alpha = 0.0
        elif not msg.data and self.system_active:
            self.system_active = False

    def _raw_cb(self, msg: String, rid: int):
        try:
            entries = msg.data.strip().split(',')
            for e in entries:
                if not e:
                    continue
                parts = e.strip().split(';')
                if len(parts) != 5:
                    continue
                data_id = int(parts[0])
                exp = 4 if rid == 3 else rid
                if data_id != exp:
                    continue
                self.latest_batt[rid] = float(parts[3])
                self.latest_diff[rid] = float(parts[4])
        except Exception:
            pass

    def _spd_cb(self, msg: Float64, rid: int):
        self.prev_speed[rid] = self.latest_speed[rid]
        self.latest_speed[rid] = float(msg.data)

    def _cmd_cb(self, msg: Twist, rid: int):
        v_cmd = float(msg.linear.x)
        self.latest_cmd[rid] = v_cmd
        self._apply_control(rid, v_cmd)

    def _features_policy(self, rid: int, v_cmd: float, u_base: float):
        v_res = self.latest_speed[rid] - v_cmd
        v_res_n = v_res / 0.15
        diff_n = self.latest_diff[rid] / 0.6
        batt_n = (self.latest_batt[rid] - 2.75) / 2.75
        cmd_n = v_cmd / 1.0
        ubase_n = u_base / 1000.0
        return torch.FloatTensor([[v_res_n, diff_n, batt_n, cmd_n, ubase_n]])

    def _features_forward(self, rid: int, u_total: float):
        u_n = u_total / 1000.0
        batt_n = (self.latest_batt[rid] - 2.75) / 2.75
        diff_n = self.latest_diff[rid] / 0.6
        vprev_n = self.prev_speed[rid] / 1.0
        return torch.FloatTensor([[u_n, batt_n, diff_n, vprev_n]])

    def _apply_control(self, rid: int, v_cmd: float):
        u_base = self.map_A * v_cmd + self.map_B
        u_res = 0.0
        elapsed = (time.time() - self.start_time) if (self.system_active and self.start_time) else 0.0
        in_warmup = self.system_active and (elapsed <= self.warmup_time)
        in_pretrain = self.system_active and (self.warmup_time < elapsed <= self.warmup_time + self.pretrain_duration)
        in_correction = self.system_active and (elapsed > self.warmup_time + self.pretrain_duration)

        if in_correction:
            self.models[rid]['pi'].eval()
            with torch.no_grad():
                pi_in = self._features_policy(rid, v_cmd, u_base)
                u_res = float(self.models[rid]['pi'](pi_in).item())
            u_res = np.clip(u_res, -self.res_max, self.res_max)
            u_res = float(np.clip(u_res,
                                  self.prev_u_res[rid] - self.res_delta_max,
                                  self.prev_u_res[rid] + self.res_delta_max))
            self.prev_u_res[rid] = u_res

            # Apply full residual authority in correction phase
            self.alpha = 1.0

        # During warmup and pretrain, enforce pure physical map (alpha=0) and avoid using untrained forward model in actuation
        u_total = float(np.clip(u_base + ((0.0 if (in_warmup or in_pretrain) else self.alpha) * u_res), 0.0, 999.0))

        self.u_sent_pubs[rid].publish(Float64(data=float(u_base)))

        # Choose speed for motor string: ALWAYS use physical inverse so speed matches u_total
        # This keeps the on-robot controller consistent with motor units and avoids unintended slowdowns
        v_for_string = float(np.clip((u_total - self.map_B) / self.map_A, 0.0, 1.0))

        fmt = self._fmt(rid)
        speed_int = int(v_for_string * 1000)
        motor_cmd = f"{fmt['prefix']}{int(u_total):03d}{speed_int:03d}{fmt['suffix']}"
        self.motor_cmd_str_pubs[rid].publish(String(data=motor_cmd))

        corr = Twist()
        corr.linear.x = v_for_string
        corr.angular.z = 0.0
        self.corrected_cmd_pubs[rid].publish(corr)

        # Only collect data after warmup window
        if not in_warmup:
            self.buf[rid].append({
                'u_total': u_total,
                'v_cmd': v_cmd,
                'v_real': self.latest_speed[rid],
                'batt': self.latest_batt[rid],
                'diff': self.latest_diff[rid],
                'v_prev': self.prev_speed[rid],
                'u_res': u_res,
            })

    def _fmt(self, rid: int):
        return {1: {'prefix': 'FF', 'suffix': 'E'},
                2: {'prefix': 'AA', 'suffix': 'B'},
                3: {'prefix': 'GG', 'suffix': 'H'}}[rid]

    def _train_step(self):
        if not self.system_active or self.start_time is None:
            return
        now = time.time()
        elapsed = (now - self.start_time) if self.start_time else 0.0
        warm = elapsed <= self.warmup_time
        pretrain = (self.warmup_time < elapsed <= self.warmup_time + self.pretrain_duration)
        correction = elapsed > (self.warmup_time + self.pretrain_duration)

        for rid in [1, 2, 3]:
            data = list(self.buf[rid])
            if len(data) < 64:
                continue

            # Train forward model (skip during warmup by virtue of no data collected if desired)
            if not warm:
                Xf = torch.FloatTensor([[d['u_total']/1000.0,
                                         (d['batt']-2.75)/2.75,
                                         d['diff']/0.6,
                                         d['v_prev']/1.0] for d in data])
                yv = torch.FloatTensor([[d['v_real']] for d in data])
                self.models[rid]['fwd'].train()
                self.opt_f[rid].zero_grad()
                vhat = self.models[rid]['fwd'](Xf)
                loss_f = nn.SmoothL1Loss(beta=0.05)(vhat, yv) + 1e-4*sum(p.pow(2).sum() for p in self.models[rid]['fwd'].parameters())
                loss_f.backward()
                torch.nn.utils.clip_grad_norm_(self.models[rid]['fwd'].parameters(), 1.0)
                self.opt_f[rid].step()

            # Train policy: in pretrain use shadow utot (alpha_train=1); in correction match applied alpha
            if pretrain or correction:
                Xpi = torch.FloatTensor([[ (d['v_real']-d['v_cmd'])/0.15,
                                           d['diff']/0.6,
                                           (d['batt']-2.75)/2.75,
                                           d['v_cmd']/1.0,
                                           (self.map_A*d['v_cmd']+self.map_B)/1000.0 ] for d in data])
                self.models[rid]['pi'].train()
                self.opt_pi[rid].zero_grad()
                ures = self.models[rid]['pi'](Xpi)
                ures = torch.clamp(ures, -self.res_max, self.res_max)
                ubase = torch.FloatTensor([[self.map_A*d['v_cmd']+self.map_B] for d in data])
                alpha_train = 1.0 if pretrain else self.alpha
                utot = torch.clamp(ubase + alpha_train*ures, 0.0, 999.0)
                vf_in = torch.FloatTensor([[ut/1000.0,
                                            (d['batt']-2.75)/2.75,
                                            d['diff']/0.6,
                                            d['v_prev']/1.0] for ut, d in zip(utot.squeeze(1).tolist(), data)])
                vpred = self.models[rid]['fwd'](vf_in)
                vcmd = torch.FloatTensor([[d['v_cmd']] for d in data])
                loss_p = nn.SmoothL1Loss(beta=0.05)(vpred, vcmd) + 1e-2*(ures.pow(2).mean())
                loss_p.backward()
                torch.nn.utils.clip_grad_norm_(self.models[rid]['pi'].parameters(), 1.0)
                self.opt_pi[rid].step()


def main():
    rclpy.init()
    node = PerfResidualNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
