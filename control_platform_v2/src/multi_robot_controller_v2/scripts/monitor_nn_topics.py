#!/usr/bin/env python3
"""
Monitor Pure NN topics to debug data flow
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool
from geometry_msgs.msg import Twist
import time

class NNMonitor(Node):
    def __init__(self):
        super().__init__('nn_monitor')
        
        self.start_time = time.time()
        self.nn_active = False
        self.cmd_count = {1: 0, 2: 0, 3: 0}
        self.nn_cmd_count = {1: 0, 2: 0, 3: 0}
        
        # Monitor NN activation
        self.create_subscription(Bool, '/pure_nn/active', self.nn_active_cb, 10)
        
        # Monitor for each robot
        for rid in [1, 2, 3]:
            # MPC commands
            self.create_subscription(
                Twist, f'/robot_{rid}/cmd_vel',
                lambda m, r=rid: self.cmd_vel_cb(m, r), 10)
            
            # NN motor commands
            self.create_subscription(
                String, f'/robot_{rid}/nn_motor_cmd',
                lambda m, r=rid: self.nn_cmd_cb(m, r), 10)
        
        self.get_logger().info('NN Monitor started - waiting for messages...')
        
        # Timer for status
        self.create_timer(5.0, self.print_status)
    
    def nn_active_cb(self, msg):
        if msg.data and not self.nn_active:
            elapsed = time.time() - self.start_time
            self.get_logger().info(f'='*60)
            self.get_logger().info(f'NN ACTIVATED at {elapsed:.1f}s')
            self.get_logger().info(f'='*60)
        self.nn_active = msg.data
    
    def cmd_vel_cb(self, msg, rid):
        self.cmd_count[rid] += 1
        if self.cmd_count[rid] == 1 or self.cmd_count[rid] % 100 == 0:
            elapsed = time.time() - self.start_time
            self.get_logger().info(f't={elapsed:.1f}s: Robot {rid} cmd_vel #{self.cmd_count[rid]}: {msg.linear.x:.4f} m/s')
    
    def nn_cmd_cb(self, msg, rid):
        self.nn_cmd_count[rid] += 1
        elapsed = time.time() - self.start_time
        # Log all NN commands (they should only appear after 110s)
        self.get_logger().info(f't={elapsed:.1f}s: Robot {rid} NN_CMD #{self.nn_cmd_count[rid]}: "{msg.data}"')
    
    def print_status(self):
        elapsed = time.time() - self.start_time
        self.get_logger().info(f'\n--- Status at {elapsed:.1f}s ---')
        self.get_logger().info(f'NN Active: {self.nn_active}')
        for rid in [1, 2, 3]:
            self.get_logger().info(f'Robot {rid}: {self.cmd_count[rid]} cmd_vel, {self.nn_cmd_count[rid]} nn_cmds')
        
        if elapsed > 110 and sum(self.nn_cmd_count.values()) == 0:
            self.get_logger().warn('⚠️  NO NN COMMANDS RECEIVED AFTER 110s!')

def main():
    rclpy.init()
    node = NNMonitor()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()