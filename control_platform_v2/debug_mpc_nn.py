#!/usr/bin/env python3
"""
Debug script to monitor MPC and Pure NN interaction
Shows whether MPC continues publishing when NN takes over
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String, Float64
import time

class MPCNNDebugger(Node):
    def __init__(self):
        super().__init__('mpc_nn_debugger')
        
        self.nn_active = False
        self.last_mpc_cmd_time = {1: None, 2: None, 3: None}
        self.last_nn_cmd_time = {1: None, 2: None, 3: None}
        self.mpc_cmd_count = {1: 0, 2: 0, 3: 0}
        self.nn_cmd_count = {1: 0, 2: 0, 3: 0}
        
        # Subscribe to NN active status
        self.create_subscription(Bool, '/pure_nn/active', self.nn_active_callback, 10)
        
        # Monitor MPC commands (cmd_vel)
        for rid in [1, 2, 3]:
            self.create_subscription(
                Twist, f'/robot_{rid}/cmd_vel',
                lambda msg, r=rid: self.mpc_cmd_callback(msg, r), 10
            )
            
            # Monitor NN motor commands
            self.create_subscription(
                String, f'/robot_{rid}/nn_motor_cmd',
                lambda msg, r=rid: self.nn_cmd_callback(msg, r), 10
            )
        
        # Status timer
        self.create_timer(2.0, self.print_status)
        
        self.get_logger().info('MPC-NN Debugger started - monitoring command flow...')
        self.start_time = time.time()
    
    def nn_active_callback(self, msg):
        old_state = self.nn_active
        self.nn_active = msg.data
        if self.nn_active and not old_state:
            elapsed = time.time() - self.start_time
            self.get_logger().info(f'🚀 NN ACTIVATED at t={elapsed:.1f}s')
            self.get_logger().info('='*60)
    
    def mpc_cmd_callback(self, msg, robot_id):
        self.last_mpc_cmd_time[robot_id] = time.time()
        self.mpc_cmd_count[robot_id] += 1
        
        # Log every 100th command to avoid spam
        if self.mpc_cmd_count[robot_id] % 100 == 0:
            self.get_logger().debug(f'R{robot_id} MPC cmd #{self.mpc_cmd_count[robot_id]}: v={msg.linear.x:.3f} m/s')
    
    def nn_cmd_callback(self, msg, robot_id):
        self.last_nn_cmd_time[robot_id] = time.time()
        self.nn_cmd_count[robot_id] += 1
        
        # Log every 100th command
        if self.nn_cmd_count[robot_id] % 100 == 0:
            self.get_logger().debug(f'R{robot_id} NN cmd #{self.nn_cmd_count[robot_id]}: {msg.data}')
    
    def print_status(self):
        now = time.time()
        elapsed = now - self.start_time
        
        self.get_logger().info(f'\n{"="*60}')
        self.get_logger().info(f'Time: {elapsed:.1f}s | NN Active: {self.nn_active}')
        self.get_logger().info(f'{"-"*60}')
        
        for rid in [1, 2, 3]:
            mpc_age = 'Never' if self.last_mpc_cmd_time[rid] is None else f'{now - self.last_mpc_cmd_time[rid]:.1f}s ago'
            nn_age = 'Never' if self.last_nn_cmd_time[rid] is None else f'{now - self.last_nn_cmd_time[rid]:.1f}s ago'
            
            mpc_status = '✅ ACTIVE' if (self.last_mpc_cmd_time[rid] and (now - self.last_mpc_cmd_time[rid]) < 1.0) else '❌ STOPPED'
            nn_status = '✅ ACTIVE' if (self.last_nn_cmd_time[rid] and (now - self.last_nn_cmd_time[rid]) < 1.0) else '⏸️  INACTIVE'
            
            self.get_logger().info(
                f'Robot {rid}: MPC {mpc_status} (last: {mpc_age}, count: {self.mpc_cmd_count[rid]}) | '
                f'NN {nn_status} (last: {nn_age}, count: {self.nn_cmd_count[rid]})'
            )
        
        if self.nn_active:
            # Check if MPC is still publishing
            all_mpc_active = all(
                self.last_mpc_cmd_time[rid] and (now - self.last_mpc_cmd_time[rid]) < 1.0 
                for rid in [1, 2, 3]
            )
            
            if all_mpc_active:
                self.get_logger().info('✅ MPC is STILL PUBLISHING commands (NN using them as input)')
            else:
                self.get_logger().warn('⚠️  MPC appears to have STOPPED publishing!')

def main():
    rclpy.init()
    node = MPCNNDebugger()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()