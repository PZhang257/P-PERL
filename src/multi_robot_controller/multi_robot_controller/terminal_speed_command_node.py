#!/usr/bin/env python3
"""
Terminal Speed Command Node (interactive)

Purpose
-------
Provide an interactive command source that publishes per-robot speed commands
(`/robot_X/cmd_vel`) driven by terminal input.

Why this fits the existing platform
-----------------------------------
- Publishes the same /robot_X/cmd_vel topics as MPC/ACC controllers.
- Works with PERL residual learning nodes (they subscribe to /robot_X/cmd_vel).
- Commands are recorded by data_logger_node (it subscribes to /robot_X/cmd_vel).
- Respects /system/start_control (manual start/stop) like other algorithms.

Usage (examples)
----------------
Run in its own terminal (recommended for interactive input):
  source ~/PERL/src/install/setup.bash
  python3 ~/PERL/src/multi_robot_controller/multi_robot_controller/terminal_speed_command_node.py

Input formats:
  start           # request system start (send /system/manual_start := true)
  stop            # request system stop  (send /system/manual_start := false)
  1 0.25          # set robot 1 speed to 0.25 m/s
  r2 0.10         # set robot 2 speed to 0.10 m/s
  all 0.20        # set all robots to 0.20 m/s
  0.10 0.15 0.20  # set r1/r2/r3 respectively
  status          # print current setpoints
  zero            # set all to 0.0
  help            # show help
  quit            # shutdown this node
"""

from __future__ import annotations

import sys
import threading
from typing import Dict, Optional, Tuple

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
from geometry_msgs.msg import Twist
from std_msgs.msg import String as StringMsg


DT = 0.10
V_MIN = 0.0
# Use 0.999 so speed*1000 stays within 3 digits for the robot protocol field.
V_MAX = 0.999

# Requested: use current default motor map
MAP_A = 630.0
MAP_B = 10.0

ROBOT_CMD_FORMAT = {
    1: {"prefix": "FF", "suffix": "E"},
    2: {"prefix": "AA", "suffix": "B"},
    3: {"prefix": "GG", "suffix": "H"},
}


def _parse_robot_token(token: str) -> Optional[int]:
    t = token.strip().lower()
    if t.startswith("robot_"):
        t = t.replace("robot_", "", 1)
    if t.startswith("robot"):
        t = t.replace("robot", "", 1)
    if t.startswith("r"):
        t = t.replace("r", "", 1)
    if t.isdigit():
        rid = int(t)
        if rid in (1, 2, 3):
            return rid
    return None


def _try_parse_float(token: str) -> Optional[float]:
    try:
        return float(token)
    except Exception:
        return None


class TerminalSpeedCommandNode(Node):
    def __init__(self):
        super().__init__("terminal_speed_command_node")
        self._lock = threading.Lock()
        self._setpoints: Dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._active = False  # driven by coordinator signals
        self._system_status = "unknown"

        # Publishers (same interface as MPC/ACC)
        self._cmd_pubs = {
            rid: self.create_publisher(Twist, f"/robot_{rid}/cmd_vel", 10)
            for rid in (1, 2, 3)
        }

        # Motor command string publisher (what robot_interface_node actually uses)
        self._motor_cmd_pubs = {
            rid: self.create_publisher(StringMsg, f"/robot_{rid}/motor_cmd_string", 10)
            for rid in (1, 2, 3)
        }

        # Manual start publisher (user-typed start/stop)
        self._manual_start_pub = self.create_publisher(Bool, "/system/manual_start", 10)

        # Respect coordinator start/stop
        self.create_subscription(Bool, "/system/start_control", self._start_cb, 10)
        self.create_subscription(String, "/system/status", self._status_cb, 10)

        # Publish loop (10 Hz default)
        self.create_timer(DT, self._publish_loop)

        self._stdin_thread = threading.Thread(target=self._stdin_loop, daemon=True)
        self._stdin_thread.start()
        self.get_logger().info("Terminal speed command node ready. Type 'help' for commands.")

    # ------------------------ Interactive Input ------------------------ #
    def _print_help(self):
        msg = (
            "\nTerminalSpeedCommandNode commands:\n"
            "  start                Request system start (manual start)\n"
            "  stop                 Request system stop (manual stop)\n"
            "  <rid> <speed>        Set robot speed, e.g. '1 0.25' or 'r2 0.10'\n"
            "  <s1> <s2> <s3>       Set r1/r2/r3 speeds, e.g. '0.10 0.15 0.20'\n"
            "  all <speed>          Set all robots to the same speed\n"
            "  status               Show current setpoints and active state\n"
            "  zero                 Set all speeds to 0.0\n"
            "  help                 Show this help\n"
            "  quit                 Shutdown this node\n"
            "\nNotes:\n"
            "  - Speeds are in m/s and will be clamped.\n"
            f"  - Range: [{V_MIN:.3f}, {V_MAX:.3f}] (no negative speed).\n"
            f"  - Motor map: u = {MAP_A:.1f} * v + {MAP_B:.1f}\n"
            "  - Publishing only happens when the system is running.\n"
            "    (SystemCoordinator publishes /system/start_control := true.)\n"
            "  - If you type 'start' before all robots connect, the coordinator\n"
            "    will refuse; type 'start' again after all robots are connected.\n"
        )
        self.get_logger().info(msg)

    def _status(self):
        with self._lock:
            s = dict(self._setpoints)
        self.get_logger().info(
            f"system_status={self._system_status} active={self._active} "
            f"setpoints: r1={s[1]:.3f}, r2={s[2]:.3f}, r3={s[3]:.3f}"
        )

    def _apply_setpoint(self, rid: int, speed: float):
        clamped = max(min(float(speed), V_MAX), V_MIN)
        with self._lock:
            self._setpoints[rid] = clamped
        self.get_logger().info(f"Set robot {rid} speed: {clamped:.3f} m/s")

    def _apply_all(self, speed: float):
        for rid in (1, 2, 3):
            self._apply_setpoint(rid, speed)

    def _apply_triplet(self, s1: float, s2: float, s3: float):
        self._apply_setpoint(1, s1)
        self._apply_setpoint(2, s2)
        self._apply_setpoint(3, s3)

    def _send_manual_start(self, start: bool):
        msg = Bool()
        msg.data = bool(start)
        self._manual_start_pub.publish(msg)
        if start:
            self.get_logger().info(
                f"Sent manual START. If system isn't ready (status={self._system_status}), type 'start' again later."
            )
        else:
            self.get_logger().info("Sent manual STOP.")

    def _parse_line(self, line: str) -> Tuple[str, Tuple]:
        text = line.strip()
        if not text:
            return ("noop", ())

        lower = text.lower()
        if lower in ("start",):
            return ("start", ())
        if lower in ("stop",):
            return ("stop", ())
        if lower in ("help", "h", "?"):
            return ("help", ())
        if lower in ("status", "s"):
            return ("status", ())
        if lower in ("zero", "stop", "halt"):
            return ("all", (0.0,))
        if lower in ("quit", "exit", "q"):
            return ("quit", ())

        parts = text.split()
        if len(parts) == 2:
            if parts[0].lower() == "all":
                v = _try_parse_float(parts[1])
                if v is not None:
                    return ("all", (v,))
            rid = _parse_robot_token(parts[0])
            v = _try_parse_float(parts[1])
            if rid is not None and v is not None:
                return ("one", (rid, v))

        if len(parts) == 3:
            v1 = _try_parse_float(parts[0])
            v2 = _try_parse_float(parts[1])
            v3 = _try_parse_float(parts[2])
            if v1 is not None and v2 is not None and v3 is not None:
                return ("triple", (v1, v2, v3))

        return ("invalid", (text,))

    def _stdin_loop(self):
        # Keep reading stdin until shutdown. When launched under ros2 launch,
        # stdin may not be connected; in that case, this will return EOF and exit.
        try:
            while rclpy.ok():
                line = sys.stdin.readline()
                if not line:
                    # EOF (non-interactive context)
                    break
                action, args = self._parse_line(line)
                if action == "noop":
                    continue
                if action == "help":
                    self._print_help()
                elif action == "status":
                    self._status()
                elif action == "start":
                    self._send_manual_start(True)
                elif action == "stop":
                    self._send_manual_start(False)
                    self._publish_zeros()
                elif action == "one":
                    rid, v = args
                    self._apply_setpoint(int(rid), float(v))
                elif action == "all":
                    (v,) = args
                    self._apply_all(float(v))
                elif action == "triple":
                    v1, v2, v3 = args
                    self._apply_triplet(float(v1), float(v2), float(v3))
                elif action == "quit":
                    self.get_logger().info("Shutting down on user request.")
                    self._send_manual_start(False)
                    self._publish_zeros()
                    rclpy.shutdown()
                    break
                else:
                    (raw,) = args
                    self.get_logger().warn(
                        f"Unrecognized input: {raw!r}. Type 'help' for examples."
                    )
        except Exception as e:
            self.get_logger().warn(f"stdin loop stopped: {e}")

    # ------------------------ ROS Callbacks ------------------------ #
    def _start_cb(self, msg: Bool):
        if bool(msg.data) and not self._active:
            self._active = True
            self.get_logger().info("Control STARTED (publishing /robot_X/cmd_vel)")
        elif (not bool(msg.data)) and self._active:
            self._active = False
            self.get_logger().warn("Control STOPPED (sending zero commands)")
            self._publish_zeros()

    def _status_cb(self, msg: String):
        prev = self._system_status
        self._system_status = msg.data

        # If coordinator status changes away from running, force stop for safety.
        if prev == "running" and self._system_status != "running":
            if self._active:
                self.get_logger().warn(
                    f"System status changed {prev!r} → {self._system_status!r}; stopping commands."
                )
            self._active = False
            self._publish_zeros()
        elif self._system_status == "running" and not self._active:
            # This makes the node robust if it starts after /system/start_control was already published.
            self._active = True

    def _publish_zeros(self):
        zero = Twist()
        zero.linear.x = 0.0
        zero.angular.z = 0.0
        for pub in self._cmd_pubs.values():
            pub.publish(zero)
        for rid, pub in self._motor_cmd_pubs.items():
            fmt = ROBOT_CMD_FORMAT[rid]
            motor_cmd = f"{fmt['prefix']}000000{fmt['suffix']}"
            pub.publish(StringMsg(data=motor_cmd))

    def _publish_loop(self):
        if not self._active:
            return
        with self._lock:
            setpoints = dict(self._setpoints)
        for rid, v in setpoints.items():
            msg = Twist()
            speed = max(min(float(v), V_MAX), V_MIN)
            msg.linear.x = speed
            msg.angular.z = 0.0
            self._cmd_pubs[rid].publish(msg)

            u_cmd = int(MAP_A * speed + MAP_B)
            u_cmd = max(0, min(999, u_cmd))
            speed_int = int(speed * 1000)
            speed_int = max(0, min(999, speed_int))
            fmt = ROBOT_CMD_FORMAT[rid]
            motor_cmd_str = f"{fmt['prefix']}{u_cmd:03d}{speed_int:03d}{fmt['suffix']}"
            self._motor_cmd_pubs[rid].publish(StringMsg(data=motor_cmd_str))


def main():
    rclpy.init()
    node = TerminalSpeedCommandNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
