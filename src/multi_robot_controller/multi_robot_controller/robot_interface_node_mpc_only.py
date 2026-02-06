#!/usr/bin/env python3
"""
Robot Interface Node (MPC‑only variant)

This variant directly maps /robot_X/cmd_vel from the MPC controller
into motor command strings and sends them to the robot over TCP.

It does not rely on residual learning nodes. Existing working nodes
remain unchanged; this is an additive executable.
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Float64
from geometry_msgs.msg import Twist
import socket
import threading
import numpy as np
import time
import yaml
import os


class RobotInterfaceNodeMPCOnly(Node):
    def __init__(self, robot_id: int, port: int, command_prefix: str, command_suffix: str):
        super().__init__(f'robot_{robot_id}_interface_mpc_only')

        self.robot_id = robot_id
        self.port = port
        self.command_prefix = command_prefix
        self.command_suffix = command_suffix
        self.host = '192.168.1.103'

        # Load configuration
        self.load_config()

        # Socket setup
        self.socket = None
        self.client_socket = None
        self.running = True
        self.robot_connected = False

        # ROS 2 Publishers
        self.speed_pub = self.create_publisher(Float64, f'/robot_{robot_id}/actual_speed', 10)
        self.position_pub = self.create_publisher(Float64, f'/robot_{robot_id}/position', 10)
        self.raw_data_pub = self.create_publisher(String, f'/robot_{robot_id}/raw_data', 10)
        self.connection_pub = self.create_publisher(String, f'/robot_{robot_id}/connection_status', 10)
        self.battery_pub = self.create_publisher(Float64, f'/robot_{robot_id}/battery_voltage', 10)
        self.wheel_diff_pub = self.create_publisher(Float64, f'/robot_{robot_id}/wheel_diff', 10)
        self.sent_cmd_pub = self.create_publisher(String, f'/robot_{robot_id}/sent_command', 10)

        # ROS 2 Subscriber: consume MPC velocity commands directly
        self.cmd_sub = self.create_subscription(
            Twist, f'/robot_{robot_id}/cmd_vel', self.cmd_callback, 10
        )

        # State for processing
        self.current_speed = 0.0
        self.initial_position = self.get_initial_position()
        self.current_position = self.initial_position
        self.encoder_distance = 0.0
        self.distance_traveled = []

        # Latest diagnostics
        self.latest_battery = 5.0
        self.latest_speed_diff = 0.0

        # Motor mapping (physical map): u = A*v + B
        # Override A to 500 for MPC-only variant to match dual-head behavior
        motor_map = self.config.get('control', {}).get('motor_map', {})
        self.map_A = 500.0
        self.map_B = float(motor_map.get('B', 10.0))

        # Start socket server
        self.setup_socket()

        # Command to send
        self.current_command = f"{self.command_prefix}000000{self.command_suffix}"
        self._cmd_count = 0

        # Timer for connection status
        self.status_timer = self.create_timer(1.0, self.publish_connection_status)

        self.get_logger().info(f'[MPC‑only] Robot {robot_id} interface initialized on port {port}')
        self.get_logger().info(f'Initial position: {self.initial_position:.2f} m')
        self.get_logger().info(f'Motor map: u = {self.map_A}*v + {self.map_B}')

    def load_config(self):
        try:
            config_path = os.path.expanduser('~/PERL/src/multi_robot_controller/config/robot_params.yaml')
            with open(config_path, 'r') as file:
                self.config = yaml.safe_load(file)
        except Exception as e:
            self.get_logger().warn(f'Could not load config: {e}. Using defaults.')
            self.config = {}

    def get_initial_position(self):
        defaults = {1: 0.0, 2: -0.95, 3: -1.90}
        if self.config:
            try:
                robot_key = f'robot_{self.robot_id}'
                return self.config['robots'][robot_key].get('initial_position', defaults[self.robot_id])
            except Exception:
                pass
        return defaults.get(self.robot_id, 0.0)

    def setup_socket(self):
        try:
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.socket.bind((self.host, self.port))
            self.socket.listen(1)
            self.socket.settimeout(1.0)
            self.get_logger().info(f'Listening on {self.host}:{self.port}')

            # Accept connection in separate thread
            self.accept_thread = threading.Thread(target=self.accept_connection)
            self.accept_thread.daemon = True
            self.accept_thread.start()

        except Exception as e:
            self.get_logger().error(f'Socket setup failed: {e}')

    def accept_connection(self):
        while self.running:
            try:
                self.client_socket, addr = self.socket.accept()
                self.get_logger().info(f'Robot {self.robot_id} connected from {addr}')

                self.robot_connected = True
                self.publish_connection_status()

                self.send_thread = threading.Thread(target=self.send_commands)
                self.recv_thread = threading.Thread(target=self.receive_data)
                self.send_thread.daemon = True
                self.recv_thread.daemon = True
                self.send_thread.start()
                self.recv_thread.start()

                self.send_thread.join()
                self.recv_thread.join()

                self.robot_connected = False
                self.publish_connection_status()
                self.get_logger().warn(f'Robot {self.robot_id} disconnected')

            except socket.timeout:
                continue
            except Exception as e:
                self.get_logger().error(f'Accept connection error: {e}')
                self.robot_connected = False

    def publish_connection_status(self):
        msg = String()
        msg.data = 'connected' if self.robot_connected else 'disconnected'
        self.connection_pub.publish(msg)

    def cmd_callback(self, msg: Twist):
        """Map MPC velocity command to motor command string immediately."""
        speed = float(msg.linear.x)
        u_cmd = int(self.map_A * abs(speed) + self.map_B)
        speed_int = int(abs(speed) * 1000)
        self.current_command = f"{self.command_prefix}{u_cmd:03d}{speed_int:03d}{self.command_suffix}"

        # Debug every 10th command
        self._cmd_count += 1
        if self._cmd_count % 10 == 0:
            self.get_logger().debug(
                f'[MPC‑only] Speed={speed:.3f} m/s → u={u_cmd}, Cmd="{self.current_command}"'
            )

    def send_commands(self):
        while self.running and self.client_socket and self.robot_connected:
            try:
                self.client_socket.send(bytes(self.current_command, 'utf-8'))

                sent_msg = String()
                sent_msg.data = self.current_command
                self.sent_cmd_pub.publish(sent_msg)

                time.sleep(0.05)
            except Exception as e:
                self.get_logger().error(f'Send error: {e}')
                self.robot_connected = False
                break

    def receive_data(self):
        while self.running and self.client_socket and self.robot_connected:
            try:
                buf = self.client_socket.recv(256)
                if not buf:
                    break

                raw_str = buf.decode('utf-8')
                raw_msg = String()
                raw_msg.data = raw_str
                self.raw_data_pub.publish(raw_msg)

                self.parse_robot_data(raw_str)
            except Exception as e:
                self.get_logger().error(f'Receive error: {e}')
                self.robot_connected = False
                break

    def parse_robot_data(self, raw_str: str):
        # Expect comma-separated entries; each with 5 semicolon-separated fields
        split_arr = raw_str.split(',')
        expected_id = 4 if self.robot_id == 3 else self.robot_id

        time_data = []
        speed_data = []
        battery_data = []
        speed_diff_data = []

        for entry in split_arr:
            entry = entry.strip()
            if not entry:
                continue

            parts = entry.split(';')
            if len(parts) != 5:
                continue
            try:
                robot_id = int(parts[0])
                dtime_ms = float(parts[1])
                realspeed = float(parts[2])
                battery = float(parts[3])
                speed_diff = float(parts[4])

                if robot_id != expected_id:
                    continue
                if not (0 <= realspeed <= 2.0):
                    continue
                if not (0 < dtime_ms <= 1000):
                    continue
                if not (0 < battery <= 10):
                    continue
                if not (-0.5 <= speed_diff <= 0.5):
                    continue

                time_data.append(dtime_ms)
                speed_data.append(realspeed)
                battery_data.append(battery)
                speed_diff_data.append(speed_diff)
            except Exception:
                continue

        if not time_data:
            return

        # Integrate distance from valid samples
        time_seconds = [t / 1000.0 for t in time_data]
        distances = [speed_data[i] * time_seconds[i] for i in range(len(speed_data))]
        total_distance = sum(distances)
        self.distance_traveled.append(total_distance)
        self.encoder_distance = sum(self.distance_traveled)
        self.current_position = self.initial_position + self.encoder_distance

        # Average values
        self.current_speed = round(float(np.mean(speed_data)), 3)
        self.latest_battery = round(float(np.mean(battery_data)), 2)
        self.latest_speed_diff = round(float(np.mean(speed_diff_data)), 1)

        # Publish processed data
        self.speed_pub.publish(Float64(data=self.current_speed))
        self.position_pub.publish(Float64(data=self.current_position))
        self.battery_pub.publish(Float64(data=self.latest_battery))
        self.wheel_diff_pub.publish(Float64(data=self.latest_speed_diff))

    def shutdown(self):
        self.running = False
        self.robot_connected = False
        if self.client_socket:
            try:
                stop_command = f"{self.command_prefix}000000{self.command_suffix}"
                self.client_socket.send(bytes(stop_command, 'utf-8'))
                time.sleep(0.1)
            except Exception:
                pass
            self.client_socket.close()
        if self.socket:
            self.socket.close()


def main():
    rclpy.init()
    import sys
    if len(sys.argv) >= 5:
        robot_id = int(sys.argv[1])
        port = int(sys.argv[2])
        prefix = sys.argv[3]
        suffix = sys.argv[4]
    else:
        robot_id = 1
        port = 56789
        prefix = 'FF'
        suffix = 'E'

    node = RobotInterfaceNodeMPCOnly(robot_id, port, prefix, suffix)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
