#!/usr/bin/env python3
"""
NN Learning Node – publisher fix + comments in sync
Learns speed corrections for each robot and publishes /robot_X/pwm_correction
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String
from geometry_msgs.msg import Twist
import numpy as np
import pandas as pd
import yaml
import os
import time
import pickle
from collections import deque
from pathlib import Path
import threading


# ── lightweight 1‑hidden‑layer NN ─────────────────────────────────
class LightweightNN:
    def __init__(self, input_dim=3, hidden_dim=8, lr=1e-3):
        self.W1 = 0.01 * np.random.randn(input_dim, hidden_dim)
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = 0.01 * np.random.randn(hidden_dim, 1)
        self.b2 = np.zeros((1, 1))
        self.lr = lr
        self.cache = {}
        self.last_prediction = 0.0
        self.alpha = 0.3                           # EMA factor

    @staticmethod
    def _relu(z): return np.maximum(0, z)
    @staticmethod
    def _relu_d(z): return (z > 0).astype(float)

    def forward(self, x):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        self.cache['X'] = x
        self.cache['Z1'] = x @ self.W1 + self.b1
        self.cache['A1'] = self._relu(self.cache['Z1'])
        self.cache['Z2'] = self.cache['A1'] @ self.W2 + self.b2
        return self.cache['Z2']

    def backward(self, y, y_hat):
        m = y_hat.shape[0]
        dZ2 = (y_hat - y.reshape(-1, 1)) / m
        dW2 = self.cache['A1'].T @ dZ2
        db2 = dZ2.sum(0, keepdims=True)

        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self._relu_d(self.cache['Z1'])
        dW1 = self.cache['X'].T @ dZ1
        db1 = dZ1.sum(0, keepdims=True)

        for w, dw in ((self.W1, dW1), (self.b1, db1),
                      (self.W2, dW2), (self.b2, db2)):
            w -= self.lr * dw

        return float(np.mean((y_hat - y.reshape(-1, 1))**2))

    def train_batch(self, X, y):
        y_hat = self.forward(X)
        return self.backward(y, y_hat)

    def predict_smooth(self, x):
        raw = float(self.forward(x))
        smooth = self.alpha * raw + (1 - self.alpha) * self.last_prediction
        self.last_prediction = smooth
        return smooth


# ── ROS2 node ─────────────────────────────────────────────────────
class NNLearningNode(Node):
    def __init__(self):
        super().__init__('nn_learning_node')

        self.load_config()

        self.start_time = time.time()
        self.warmup_duration = 10.0        # ignore first 10 s
        self.nn_enable_time = 50.0         # corrections start at 50 s

        # per‑robot state ----------------------------------------------------
        self.robots = {}
        self.pwm_pubs = {}
        for rid in (1, 2, 3):
            self.robots[rid] = dict(
                nn=LightweightNN(3, 8, lr=1e-3),
                buffer=dict(
                    cmd_timestamp=deque(maxlen=1000),
                    cmd_speed=deque(maxlen=1000),
                    speed_timestamp=deque(maxlen=1000),
                    actual_speed=deque(maxlen=1000),
                    battery=deque(maxlen=1000),
                    wheel_diff=deque(maxlen=1000),
                ),
                samples=0,
                clean_samples=0,
                last_cmd_speed=0.0,
                last_battery=5.0,
                last_wheel_diff=0.0,
                map_A=self.default_map_A,
                map_B=self.default_map_B,
                connected=False,
            )

            # one publisher per robot (store handle!)
            self.pwm_pubs[rid] = self.create_publisher(
                Float64, f'/robot_{rid}/pwm_correction', 10)

            # subscriptions -------------------------------------------------
            self.create_subscription(
                Twist, f'/robot_{rid}/cmd_vel',
                lambda m, r=rid: self.cmd_callback(m, r), 10)
            self.create_subscription(
                Float64, f'/robot_{rid}/actual_speed',
                lambda m, r=rid: self.speed_callback(m, r), 10)
            self.create_subscription(
                Float64, f'/robot_{rid}/battery_voltage',
                lambda m, r=rid: self.battery_callback(m, r), 10)
            self.create_subscription(
                Float64, f'/robot_{rid}/wheel_diff',
                lambda m, r=rid: self.wheel_diff_callback(m, r), 10)
            self.create_subscription(
                String, f'/robot_{rid}/connection_status',
                lambda m, r=rid: self.connection_callback(m, r), 10)

        # model directory ----------------------------------------------------
        self.model_dir = Path.home() / 'RCTB' / 'models'
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.load_models()

        # background learning thread ----------------------------------------
        self.learning_thread = threading.Thread(target=self.learning_loop, daemon=True)
        self.learning_thread.start()

        # status timer -------------------------------------------------------
        self.create_timer(5.0, self.status_update)
        self.get_logger().info('NN learning node initialised')

    # ── config --------------------------------------------------------------
    def load_config(self):
        try:
            p = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/config/robot_params.yaml')
            with open(p, 'r') as f:
                self.config = yaml.safe_load(f)
            motor_map = self.config.get('control', {}).get('motor_map', {})
            self.default_map_A = float(motor_map.get('A', 630.0))
            self.default_map_B = float(motor_map.get('B', 10.0))
        except Exception as e:
            self.get_logger().warn(f'Config load failed: {e}')
            self.config = {}
            self.default_map_A, self.default_map_B = 630.0, 10.0

    # ── helpers -------------------------------------------------------------
    def get_runtime(self): return time.time() - self.start_time
    def get_timestamp(self):
        t = self.get_clock().now().to_msg()
        return t.sec + t.nanosec * 1e-9

    # ── callbacks -----------------------------------------------------------
    def cmd_callback(self, msg, rid):
        rt = self.get_runtime()
        if rt < self.warmup_duration:
            return
        r = self.robots[rid]
        r['buffer']['cmd_timestamp'].append(self.get_timestamp())
        r['buffer']['cmd_speed'].append(msg.linear.x)
        r['last_cmd_speed'] = msg.linear.x

        if rt > self.nn_enable_time and r['clean_samples'] > 100:
            du = self.compute_correction(rid)
            self.pwm_pubs[rid].publish(Float64(data=du))

    def speed_callback(self, msg, rid):
        rt = self.get_runtime()
        if rt < self.warmup_duration:
            return
        r = self.robots[rid]
        r['buffer']['speed_timestamp'].append(self.get_timestamp())
        r['buffer']['actual_speed'].append(msg.data)
        r['buffer']['battery'].append(r['last_battery'])
        r['buffer']['wheel_diff'].append(r['last_wheel_diff'])

    def battery_callback(self, msg, rid):
        self.robots[rid]['last_battery'] = msg.data

    def wheel_diff_callback(self, msg, rid):
        self.robots[rid]['last_wheel_diff'] = msg.data

    def connection_callback(self, msg, rid):
        self.robots[rid]['connected'] = (msg.data == "connected")

    # ── correction ----------------------------------------------------------
    def compute_correction(self, rid):
        r = self.robots[rid]
        x = np.array([
            r['last_cmd_speed'],
            (r['last_battery'] - 4.2) / (5.5 - 4.2),
            min(abs(r['last_wheel_diff']) / 400.0, 1.0)
        ])
        try:
            dv = r['nn'].predict_smooth(x)
            du = r['map_A'] * dv
            u_lin = r['map_A'] * abs(r['last_cmd_speed']) + r['map_B']
            return float(np.clip(du, -0.15 * u_lin, 0.15 * u_lin))
        except Exception as e:
            self.get_logger().warn(f'Correction error R{rid}: {e}')
            return 0.0

    # ── learning loop -------------------------------------------------------
    def learning_loop(self):
        while rclpy.ok():
            for rid in (1, 2, 3):
                if self.robots[rid]['connected']:
                    self.process_robot_learning(rid)
            time.sleep(1.0)

    def process_robot_learning(self, rid):
        r = self.robots[rid]
        if len(r['buffer']['cmd_timestamp']) < 50:
            return
        try:
            cmd_df = pd.DataFrame({'t': list(r['buffer']['cmd_timestamp']),
                                   'cmd_speed': list(r['buffer']['cmd_speed'])}).sort_values('t')
            spd_df = pd.DataFrame({'t': list(r['buffer']['speed_timestamp']),
                                   'actual_speed': list(r['buffer']['actual_speed']),
                                   'battery': list(r['buffer']['battery']),
                                   'wheel_diff': list(r['buffer']['wheel_diff'])}).sort_values('t')
            merged = pd.merge_asof(spd_df, cmd_df, on='t', direction='backward').dropna()
            merged['cmd_delay'] = merged['t'] - merged.groupby('cmd_speed')['t'].transform('min')
            steady = merged[merged['cmd_delay'] > 0.2]
            steady['error'] = abs(steady['cmd_speed'] - steady['actual_speed'])
            clean = steady[steady['error'] < 0.2]
            if len(clean) < 20:
                return

            batch = clean.sample(n=min(32, len(clean)))
            X = np.vstack([
                batch['cmd_speed'].values,
                (batch['battery'].values - 4.2) / (5.5 - 4.2),
                np.clip(batch['wheel_diff'].abs().values / 50.0, 0, 1)
            ]).T
            y = (batch['cmd_speed'] - batch['actual_speed']).values
            loss = r['nn'].train_batch(X, y)

            r['samples'] += len(batch)
            r['clean_samples'] += len(batch)
            if r['samples'] % 100 == 0:
                phase = "ACTIVE" if self.get_runtime() > self.nn_enable_time else "COLLECT"
                self.get_logger().info(f'R{rid} {phase}: samp={r["clean_samples"]} loss={loss:.4e}')
                if r['clean_samples'] % 500 == 0:
                    self.save_model(rid)
        except Exception as e:
            self.get_logger().warn(f'Learning error R{rid}: {e}')

    # ── status & persistence -----------------------------------------------
    def status_update(self):
        rt = self.get_runtime()
        if rt < self.warmup_duration:
            self.get_logger().info(f'WARMUP {self.warmup_duration - rt:.1f}s')
        elif rt < self.nn_enable_time:
            self.get_logger().info(f'COLLECT {self.nn_enable_time - rt:.1f}s → NN on')
        else:
            active = [f'R{rid}:{self.robots[rid]["clean_samples"]}'
                      for rid in (1, 2, 3) if self.robots[rid]['connected']]
            if active:
                self.get_logger().info('NN ACTIVE ' + ", ".join(active))

    def save_model(self, rid):
        r = self.robots[rid]
        p = self.model_dir / f'robot_{rid}_nn_model.pkl'
        with open(p, 'wb') as f:
            pickle.dump({'W1': r['nn'].W1, 'b1': r['nn'].b1,
                         'W2': r['nn'].W2, 'b2': r['nn'].b2,
                         'samples': r['clean_samples']}, f)
        self.get_logger().info(f'Saved model R{rid} → {p}')

    def load_models(self):
        for rid in (1, 2, 3):
            p = self.model_dir / f'robot_{rid}_nn_model.pkl'
            if p.exists():
                try:
                    d = pickle.load(open(p, 'rb'))
                    r = self.robots[rid]
                    r['nn'].W1, r['nn'].b1 = d['W1'], d['b1']
                    r['nn'].W2, r['nn'].b2 = d['W2'], d['b2']
                    r['clean_samples'] = d.get('samples', 0)
                    self.get_logger().info(f'Loaded model R{rid} ({r["clean_samples"]} samp)')
                except Exception as e:
                    self.get_logger().warn(f'Model load failed R{rid}: {e}')

    # ── shutdown ------------------------------------------------------------
    def save_all_and_shutdown(self):
        for rid in (1, 2, 3):
            if self.robots[rid]['clean_samples'] > 0:
                self.save_model(rid)


def main():
    rclpy.init()
    node = NNLearningNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.save_all_and_shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

