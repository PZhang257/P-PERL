#!/usr/bin/env python3
"""
Pure NN Learning Node — U-space target as primary loss
- 主损失：MSE(u_hat, u_target)，u_target = u_prev + (v_cmd - v_act)/s_safe
- 次损失：速度损失 MSE(v_hat, v_cmd)，v_hat = v_act + s*(u_hat - u_prev)
- 小平滑项：MSE(u_hat, u_prev)
- dv/du 用 (prev_u, curr_u) 成对更新（EMA 2D: u x battery）
- 模型输出 sigmoid->[0,1]*999，发布前再 clip 到 [0,999]
- 特征：v_cmd, (v_cmd-v_act), wheel_diff, battery, u_prev_norm（5 维）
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


# ------------------------------
# NN: 5 输入 -> 1 输出 (u_hat_norm in [0,1])
# ------------------------------
class MotorPolicy(nn.Module):
    def __init__(self, input_dim=5, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.net(x)
        return self.sigmoid(y)  # [B,1] ∈ [0,1]


# ------------------------------
# dv/du 本地线性化估计 (2D EMA: u x battery)
# ------------------------------
class LocalLinearizationModel:
    def __init__(self, u_bins=8, b_bins=3, alpha=0.01,
                 u_min=0.0, u_max=999.0, b_min=4.3, b_max=5.2,
                 default_slope=1.0/630.0, slope_min=7e-4, slope_max=1.2e-3,
                 min_du=2.0, gaussian_sigma=2.0):
        self.u_bins, self.b_bins = int(u_bins), int(b_bins)
        self.alpha = float(alpha)
        self.u_min, self.u_max = float(u_min), float(u_max)
        self.b_min, self.b_max = float(b_min), float(b_max)
        self.grid = np.full((self.u_bins, self.b_bins), float(default_slope), dtype=float)
        self.count = np.zeros((self.u_bins, self.b_bins), dtype=int)
        # Store samples for median calculation
        self.slope_samples = [[[] for _ in range(self.b_bins)] for _ in range(self.u_bins)]
        self.max_samples = 30  # Keep recent 30 samples per bin
        self.slope_min, self.slope_max = float(slope_min), float(slope_max)
        self.min_du = float(min_du)
        self.gaussian_sigma = float(gaussian_sigma)
        
        # Precompute grid center coordinates for Gaussian weighting
        self.u_centers = np.linspace(self.u_min, self.u_max, self.u_bins)
        self.b_centers = np.linspace(self.b_min, self.b_max, self.b_bins)

    def _ibin_u(self, u):
        u = np.clip(float(u), self.u_min, self.u_max)
        i = int(np.floor((self.u_bins - 1) * (u - self.u_min) / (self.u_max - self.u_min)))
        return max(0, min(self.u_bins - 1, i))

    def _jbin_b(self, b):
        b = np.clip(float(b), self.b_min, self.b_max)
        j = int(np.floor((self.b_bins - 1) * (b - self.b_min) / (self.b_max - self.b_min)))
        return max(0, min(self.b_bins - 1, j))

    def update(self, u_prev, u_curr, v_prev, v_curr, battery):
        du = float(u_curr) - float(u_prev)
        if abs(du) < self.min_du:
            return self.get_slope(u_curr, battery)
        dv = float(v_curr) - float(v_prev)
        raw = dv / du
        s = float(np.clip(raw, self.slope_min, self.slope_max))
        u_mid = 0.5 * (float(u_prev) + float(u_curr))
        i, j = self._ibin_u(u_mid), self._jbin_b(battery)
        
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
            self.grid[i, j] = float(np.mean(samples))  # Use mean for small sample sizes
        else:
            self.grid[i, j] = s
            
        self.count[i, j] += 1
        return self.grid[i, j]

    def get_slope(self, u, battery):
        """Gaussian-weighted interpolation across all grid points"""
        u_val = float(np.clip(u, self.u_min, self.u_max))
        b_val = float(np.clip(battery, self.b_min, self.b_max))
        
        # Calculate Gaussian weights for all grid points
        total_weight = 0.0
        weighted_slope = 0.0
        
        for i in range(self.u_bins):
            u_center = self.u_centers[i]
            u_dist = (u_val - u_center) / (self.u_max - self.u_min)  # Normalized distance
            
            for j in range(self.b_bins):
                b_center = self.b_centers[j]
                b_dist = (b_val - b_center) / (self.b_max - self.b_min)  # Normalized distance
                
                # 2D Gaussian weight
                distance_sq = u_dist**2 + b_dist**2
                weight = np.exp(-distance_sq / (2 * self.gaussian_sigma**2))
                
                # Only include bins with actual data, otherwise use default
                if self.count[i, j] > 0:
                    slope = self.grid[i, j]
                else:
                    slope = self.grid[0, 0]  # Use default slope from first bin
                
                weighted_slope += weight * slope
                total_weight += weight
        
        # Normalize and return
        if total_weight > 1e-8:
            return float(weighted_slope / total_weight)
        else:
            return float(self.grid[0, 0])  # Fallback to default


class PureNNLearningNode(Node):
    def __init__(self):
        super().__init__('pure_nn_learning_node')

        # === 配置 ===
        self.load_config()                          # 读 A/B（仅用于可视化/日志）
        self.startup_delay = 10.0
        self.data_collection_duration = 100.0
        self.nn_takeover_time = 110.0
        
        # Robot-specific command prefixes and suffixes (matching launch file)
        self.robot_cmd_format = {
            1: {'prefix': 'FF', 'suffix': 'E'},
            2: {'prefix': 'AA', 'suffix': 'B'}, 
            3: {'prefix': 'GG', 'suffix': 'H'}
        }

        # 训练参数
        self.batch_size = 32
        self.learning_rate = 3e-3          # ↑ 学习率
        self.buffer_size = 12000
        self.train_interval = 0.10         # 每 0.1s 触发一次训练
        self.train_batches_per_tick = 3    # 每次多训 3 批

        # 损失权重
        self.w_motor = 0.90     # 主损失（u-space）
        self.w_vel   = 0.10     # 次损失（速度）
        self.w_smooth= 0.05     # 小平滑项

        # === 数据缓冲 ===
        self.data_buffers = {rid: deque(maxlen=self.buffer_size) for rid in (1,2,3)}

        # === 模型/优化器/局部线性化表 ===
        self.models = {rid: MotorPolicy(input_dim=5, hidden=64) for rid in (1,2,3)}
        self.optimizers = {rid: optim.Adam(self.models[rid].parameters(), lr=self.learning_rate) for rid in (1,2,3)}
        self.local_models = {rid: LocalLinearizationModel(default_slope=1.0/self.map_A) for rid in (1,2,3)}

        # === 状态 ===
        self.manual_start_received = False
        self.system_active = False
        self.data_collection_active = False
        self.nn_active = False
        self.manual_start_time = None

        # 最新传感数据
        self.latest_speed_diff = {1:0.0, 2:0.0, 3:0.0}
        self.latest_battery    = {1:5.0,  2:5.0,  3:5.0}
        self.latest_cmd_speed  = {1:0.0,  2:0.0,  3:0.0}
        self.latest_actual_speed = {1:0.0,2:0.0,  3:0.0}

        # motor 命令跟踪
        self.latest_u_sent = {1:0.0, 2:0.0, 3:0.0}   # 本 tick 准备发送/已发送
        self.latest_u_prev = {1:0.0, 2:0.0, 3:0.0}   # 兼容 logger 的 Float64
        # 用于 dv/du 更新的“上一条/当前条”
        self.prev_u_for_slope = {1:None, 2:None, 3:None}
        self.curr_u_for_slope = {1:None, 2:None, 3:None}

        # === 发布者 ===
        self.motor_cmd_pubs = {rid: self.create_publisher(String, f'/robot_{rid}/nn_motor_cmd', 10) for rid in (1,2,3)}
        self.motor_cmd_float_pubs = {rid: self.create_publisher(Float64, f'/robot_{rid}/motor_command', 10) for rid in (1,2,3)}
        self.sent_cmd_pubs = {rid: self.create_publisher(Float64, f'/robot_{rid}/sent_command', 10) for rid in (1,2,3)}
        self.dv_du_pubs = {rid: self.create_publisher(Float64, f'/robot_{rid}/dv_du_slope', 10) for rid in (1,2,3)}
        self.status_pub = self.create_publisher(String, '/learning/status', 10)
        self.pure_nn_active_pub = self.create_publisher(Bool, '/pure_nn/active', 10)

        # === 订阅 ===
        self.create_subscription(Bool, '/system/manual_start', self.manual_start_callback, 10)
        self.create_subscription(Bool, '/system/start_control', self.system_status_callback, 10)

        for rid in (1,2,3):
            self.create_subscription(String,  f'/robot_{rid}/raw_data',     lambda m,r=rid:self.raw_data_callback(m,r), 10)
            self.create_subscription(Float64, f'/robot_{rid}/actual_speed', lambda m,r=rid:self.speed_callback(m,r), 10)
            self.create_subscription(Twist,   f'/robot_{rid}/cmd_vel',      lambda m,r=rid:self.cmd_callback(m,r), 10)
            # 兼容：本节点也向 /sent_command 发布 Float64，logger 订这个；接口发 String，类型不同不会互连
            self.create_subscription(Float64, f'/robot_{rid}/sent_command', lambda m,r=rid:self.sent_command_callback(m,r), 10)

        # === 定时 ===
        self.status_timer = self.create_timer(5.0, self.publish_status)

        # === 存模路径 ===
        self.model_dir = os.path.expanduser('~/PERL/models')
        os.makedirs(self.model_dir, exist_ok=True)

        self.get_logger().info('Pure NN Learning Node initialized (U-space target)')
        self.get_logger().info('Waiting for /system/manual_start')

    # ------------------------------
    # 配置
    # ------------------------------
    def load_config(self):
        try:
            p = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/config/robot_params.yaml')
            with open(p, 'r') as f:
                cfg = yaml.safe_load(f)
            motor_cfg = cfg.get('motor_mapping', {})
            self.map_A = float(motor_cfg.get('A', 999.0))
            self.map_B = float(motor_cfg.get('B', 0.0))
            self.get_logger().info(f'Loaded motor mapping: A={self.map_A}, B={self.map_B}')
        except Exception as e:
            self.get_logger().warn(f'Could not load config, using defaults: {e}')
            self.map_A, self.map_B = 999.0, 0.0

    # ------------------------------
    # 回调
    # ------------------------------
    def manual_start_callback(self, msg: Bool):
        if msg.data and not self.manual_start_received:
            self.manual_start_received = True
            self.manual_start_time = time.time()
            self.get_logger().info('='*60)
            self.get_logger().info('PURE NN: Manual start received, start warmup/collection')
            self.get_logger().info('='*60)
            t = threading.Thread(target=self.learning_loop, daemon=True)
            t.start()

    def system_status_callback(self, msg: Bool):
        if msg.data and not self.system_active:
            self.system_active = True
            self.get_logger().info('System control started')
        elif not msg.data and self.system_active:
            self.system_active = False
            self.nn_active = False
            self.data_collection_active = False
            self.pure_nn_active_pub.publish(Bool(data=False))
            self.save_models()
            self.get_logger().info('System stopped, models saved')

    def raw_data_callback(self, msg: String, robot_id: int):
        # "robot_id;dtime;realspeed;battery;speed_diff"
        try:
            for entry in msg.data.strip().split(','):
                if not entry: continue
                parts = entry.strip().split(';')
                if len(parts) < 5: continue
                rid_in = int(parts[0])
                expected = 4 if robot_id == 3 else robot_id
                if rid_in != expected: continue
                battery = float(parts[3])
                speed_diff = float(parts[4])
                self.latest_battery[robot_id] = battery
                self.latest_speed_diff[robot_id] = speed_diff
        except Exception as e:
            self.get_logger().debug(f'raw_data parse error r{robot_id}: {e}')

    def speed_callback(self, msg: Float64, robot_id: int):
        # 存当前/上一帧速度
        v_curr = float(msg.data)
        v_prev = float(self.latest_actual_speed[robot_id])
        self.latest_actual_speed[robot_id] = v_curr

        # 用 (prev_u, curr_u) 成对更新 dv/du；并推进 prev_u
        pu = self.prev_u_for_slope[robot_id]
        cu = self.curr_u_for_slope[robot_id]
        if self.data_collection_active and (pu is not None) and (cu is not None):
            self.local_models[robot_id].update(pu, cu, v_prev, v_curr, self.latest_battery[robot_id])
            self.prev_u_for_slope[robot_id] = cu  # 推进 prev

    def sent_command_callback(self, msg: Float64, robot_id: int):
        # 仅供 logger/兼容：本节点自己发布的 Float64（不是接口 String）
        self.latest_u_prev[robot_id] = float(msg.data)

    def cmd_callback(self, msg: Twist, robot_id: int):
        cmd_speed = float(msg.linear.x)
        
        # Track if MPC commands are changing
        if not hasattr(self, '_prev_cmd_speed'):
            self._prev_cmd_speed = {1: None, 2: None, 3: None}
            self._cmd_unchanged_count = {1: 0, 2: 0, 3: 0}
        
        if self._prev_cmd_speed[robot_id] is not None:
            if abs(cmd_speed - self._prev_cmd_speed[robot_id]) < 0.001:
                self._cmd_unchanged_count[robot_id] += 1
                if self._cmd_unchanged_count[robot_id] == 100:  # 10 seconds of constant
                    self.get_logger().warn(
                        f'⚠️ R{robot_id}: MPC command has been constant at {cmd_speed:.3f} m/s for 10 seconds!'
                    )
            else:
                self._cmd_unchanged_count[robot_id] = 0
        self._prev_cmd_speed[robot_id] = cmd_speed
        
        self.latest_cmd_speed[robot_id] = cmd_speed

        if self.nn_active:
            motor_cmd = self.apply_nn_control(robot_id, cmd_speed)
            # Debug: Log NN inputs and outputs periodically
            if not hasattr(self, '_nn_debug_count'):
                self._nn_debug_count = {1: 0, 2: 0, 3: 0}
            self._nn_debug_count[robot_id] += 1
            if self._nn_debug_count[robot_id] % 50 == 0:  # Every 5 seconds at 10Hz
                self.get_logger().info(
                    f'🔍 R{robot_id} NN Debug: MPC cmd={cmd_speed:.3f} m/s → NN motor={motor_cmd:.1f} '
                    f'(actual_speed={self.latest_actual_speed[robot_id]:.3f}, '
                    f'battery={self.latest_battery[robot_id]:.2f}V)'
                )
        else:
            motor_cmd = self.map_A * cmd_speed + self.map_B

        # 限幅并记录
        motor_cmd = float(np.clip(motor_cmd, 0.0, 999.0))
        self.latest_u_sent[robot_id] = motor_cmd
        # 作为“当前条”，供 speed_callback 在下一帧速度回来时更新 dv/du
        self.curr_u_for_slope[robot_id] = motor_cmd

        # 发布给接口（String with robot-specific prefix/suffix）
        if self.nn_active:
            # When NN is active: Use NN's expected speed for consistency
            # The motor command from NN should correspond to this expected speed
            nn_expected_speed = (motor_cmd - self.map_B) / self.map_A
            speed_int = int(np.clip(nn_expected_speed * 1000.0, -999, 999))
        else:
            # During training (first 110s): Use MPC's original command
            # motor_cmd = A * cmd_speed + B, so this is consistent
            speed_int = int(np.clip(cmd_speed * 1000.0, -999, 999))
        
        cmd_format = self.robot_cmd_format[robot_id]
        motor_cmd_str = f"{cmd_format['prefix']}{int(motor_cmd):03d}{abs(speed_int):03d}{cmd_format['suffix']}"
        self.motor_cmd_pubs[robot_id].publish(String(data=motor_cmd_str))

        # 发布 Float64 版（给 logger）
        self.motor_cmd_float_pubs[robot_id].publish(Float64(data=motor_cmd))
        self.sent_cmd_pubs[robot_id].publish(Float64(data=motor_cmd))

        # 发布当前 dv/du
        s_now = self.local_models[robot_id].get_slope(motor_cmd, self.latest_battery[robot_id])
        self.dv_du_pubs[robot_id].publish(Float64(data=float(s_now)))

    # ------------------------------
    # 纯 NN 推理
    # ------------------------------
    def apply_nn_control(self, robot_id: int, cmd_speed: float) -> float:
        try:
            self.models[robot_id].eval()
            v_act = self.latest_actual_speed[robot_id]
            v_err = cmd_speed - v_act
            u_prev = self.prev_u_for_slope[robot_id] if (self.prev_u_for_slope[robot_id] is not None) else self.latest_u_sent[robot_id]

            x = torch.FloatTensor([[
                cmd_speed / 1.0,                 # v_cmd_norm
                v_err / 0.15,                    # residual_norm
                self.latest_speed_diff[robot_id] / 0.6,
                (self.latest_battery[robot_id] - 4.75) / 0.45,  # Normalized for 4.3-5.2V range, center 4.75V
                u_prev / 999.0
            ]])

            with torch.no_grad():
                u_hat_norm = self.models[robot_id](x).item()   # [0,1]
            return float(np.clip(u_hat_norm * 999.0, 0.0, 999.0))
        except Exception as e:
            self.get_logger().error(f'NN control error r{robot_id}: {e}')
            return float(self.map_A * cmd_speed + self.map_B)

    # ------------------------------
    # 采集
    # ------------------------------
    def collect_data(self):
        if not self.data_collection_active:
            return
        for rid in (1,2,3):
            if (self.latest_cmd_speed[rid] > 0.01) and (self.latest_actual_speed[rid] > 0.01):
                u_prev = self.prev_u_for_slope[rid] if (self.prev_u_for_slope[rid] is not None) else self.latest_u_sent[rid]
                self.data_buffers[rid].append({
                    'v_cmd': self.latest_cmd_speed[rid],
                    'v_actual': self.latest_actual_speed[rid],
                    'speed_diff': self.latest_speed_diff[rid],
                    'battery': self.latest_battery[rid],
                    'u_prev': float(u_prev)
                })

    # ------------------------------
    # 训练（U-space 主损失 + 速度次损失）
    # ------------------------------
    def train_models(self):
        for rid in (1,2,3):
            if len(self.data_buffers[rid]) < self.batch_size:
                continue

            data = list(self.data_buffers[rid])
            idx = np.random.choice(len(data), self.batch_size, replace=False)
            batch = [data[i] for i in idx]

            # === 特征（固定顺序） ===
            X = torch.FloatTensor([
                [
                    d['v_cmd'] / 1.0,
                    (d['v_cmd'] - d['v_actual']) / 0.15,
                    d['speed_diff'] / 0.6,
                    (d['battery'] - 4.75) / 0.45,  # Normalized for 4.3-5.2V range, center 4.75V
                    d['u_prev'] / 999.0
                ] for d in batch
            ])                                           # [B,5]

            # === 上下文/标签（保持张量） ===
            v_act  = torch.FloatTensor([[d['v_actual']] for d in batch])  # [B,1]
            v_cmd  = torch.FloatTensor([[d['v_cmd']]    for d in batch])  # [B,1]
            u_prev = torch.FloatTensor([[d['u_prev']]   for d in batch])  # [B,1]
            slope  = torch.FloatTensor([[self.local_models[rid].get_slope(d['u_prev'], d['battery'])]
                                        for d in batch])                  # [B,1]

            # === 前向 ===
            self.models[rid].train()
            self.optimizers[rid].zero_grad()
            u_hat_norm = self.models[rid](X)            # [B,1] in [0,1]
            u_hat      = u_hat_norm * 999.0             # [B,1]

            # === 主标签（U-space） ===
            eps = 2e-4
            s_safe = torch.clamp(slope, min=eps)
            u_target = u_prev + (v_cmd - v_act) / s_safe          # [B,1]

            # === 损失 ===
            motor_loss     = torch.mean((u_hat - u_target) ** 2)
            v_hat          = v_act + slope * (u_hat - u_prev)     # [B,1]
            velocity_loss  = torch.mean((v_hat - v_cmd) ** 2)
            smoothness_loss= torch.mean((u_hat - u_prev) ** 2)

            loss = self.w_motor * motor_loss + self.w_vel * velocity_loss + self.w_smooth * smoothness_loss
            loss.backward()
            nn.utils.clip_grad_norm_(self.models[rid].parameters(), max_norm=5.0)
            self.optimizers[rid].step()

            # 调试日志（偶尔打印）
            if np.random.rand() < 0.1:
                self.get_logger().debug(
                    f'R{rid} loss={loss.item():.4e}  motor={motor_loss.item():.4e}  vel={velocity_loss.item():.4e}  smooth={smoothness_loss.item():.4e}  buf={len(self.data_buffers[rid])}'
                )

    # ------------------------------
    # 主循环
    # ------------------------------
    def learning_loop(self):
        time.sleep(self.startup_delay)
        if not self.system_active:
            self.get_logger().warn('System not active after warmup; waiting...')
            return

        self.data_collection_active = True
        self.prev_u_for_slope = {1:self.latest_u_sent[1], 2:self.latest_u_sent[2], 3:self.latest_u_sent[3]}
        self.get_logger().info('📊 Started data collection phase')

        last_train = time.time()
        while self.system_active:
            now = time.time()
            t_since = now - self.manual_start_time if self.manual_start_time else 0.0

            # 收集
            self.collect_data()

            # 训练：提高频率与批次数
            if now - last_train >= self.train_interval:
                for _ in range(self.train_batches_per_tick):
                    self.train_models()
                last_train = now

            # 到时间接管
            if (t_since >= self.nn_takeover_time) and (not self.nn_active):
                self.nn_active = True
                self.pure_nn_active_pub.publish(Bool(data=True))
                self.get_logger().info('='*60)
                self.get_logger().info('🚀 PURE NN TAKING OVER CONTROL!')
                self.get_logger().info(f'Data collected: {sum(len(self.data_buffers[r]) for r in (1,2,3))} samples')
                self.get_logger().info('='*60)
                self.save_models()

            time.sleep(0.05)  # 20Hz 主循环

        self.get_logger().info('Learning loop ended')

    # ------------------------------
    # 存/读
    # ------------------------------
    def save_models(self):
        os.makedirs(self.model_dir, exist_ok=True)
        for rid in (1,2,3):
            path = os.path.join(self.model_dir, f'robot_{rid}_pure_nn_model.pth')
            torch.save({
                'model_state_dict': self.models[rid].state_dict(),
                'optimizer_state_dict': self.optimizers[rid].state_dict(),
                'dv_du_grid': self.local_models[rid].grid,
                'sample_count': self.local_models[rid].count
            }, path)
            self.get_logger().info(f'Saved model R{rid} -> {path}')

    def load_models(self):
        for rid in (1,2,3):
            path = os.path.join(self.model_dir, f'robot_{rid}_pure_nn_model.pth')
            if os.path.exists(path):
                ckpt = torch.load(path)
                self.models[rid].load_state_dict(ckpt['model_state_dict'])
                self.optimizers[rid].load_state_dict(ckpt['optimizer_state_dict'])
                if 'dv_du_grid' in ckpt:
                    self.local_models[rid].grid = ckpt['dv_du_grid']
                    self.local_models[rid].count = ckpt['sample_count']
                self.get_logger().info(f'Loaded model R{rid}')

    def publish_status(self):
        s = String()
        if not self.manual_start_received:
            s.data = "waiting_for_manual_start"
        elif not self.system_active:
            s.data = "waiting_for_system"
        elif self.nn_active:
            s.data = "nn_control_active"
        elif self.data_collection_active:
            elapsed = time.time() - self.manual_start_time
            s.data = f"collecting_data ({elapsed:.0f}s)"
        else:
            s.data = "warming_up"
        self.status_pub.publish(s)


def main():
    rclpy.init()
    node = PureNNLearningNode()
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

