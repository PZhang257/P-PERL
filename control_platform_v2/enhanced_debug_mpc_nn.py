#!/usr/bin/env python3
"""
Enhanced debug script to monitor the exact data flow between MPC and Pure NN
Shows what velocity commands Pure NN receives and what motor commands it generates
"""
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String, Float64
import time

class EnhancedMPCNNDebugger(Node):
    def __init__(self):
        super().__init__('enhanced_mpc_nn_debugger')
        
        self.nn_active = False
        self.start_time = time.time()
        self.nn_activation_time = None
        
        # Track commands for each robot
        self.latest_mpc_cmd = {1: 0.0, 2: 0.0, 3: 0.0}
        self.latest_nn_motor = {1: "", 2: "", 3: ""}
        self.latest_sent_cmd = {1: "", 2: "", 3: ""}
        
        # Track if commands are changing
        self.prev_mpc_cmd = {1: None, 2: None, 3: None}
        self.mpc_cmd_changes = {1: 0, 2: 0, 3: 0}
        self.mpc_cmd_constant_count = {1: 0, 2: 0, 3: 0}
        
        # Subscribe to NN active status
        self.create_subscription(Bool, '/pure_nn/active', self.nn_active_callback, 10)
        
        for rid in [1, 2, 3]:
            # Monitor MPC velocity commands
            self.create_subscription(
                Twist, f'/robot_{rid}/cmd_vel',
                lambda msg, r=rid: self.mpc_cmd_callback(msg, r), 10
            )
            
            # Monitor NN motor commands
            self.create_subscription(
                String, f'/robot_{rid}/nn_motor_cmd',
                lambda msg, r=rid: self.nn_motor_callback(msg, r), 10
            )
            
            # Monitor what's actually sent to robot
            self.create_subscription(
                String, f'/robot_{rid}/sent_command',
                lambda msg, r=rid: self.sent_cmd_callback(msg, r), 10
            )
        
        # Detailed status timer
        self.create_timer(1.0, self.print_detailed_status)
        
        self.get_logger().info('Enhanced MPC-NN Debugger started')
        self.get_logger().info('Monitoring velocity flow from MPC → Pure NN → Robot')
    
    def nn_active_callback(self, msg):
        old_state = self.nn_active
        self.nn_active = msg.data
        if self.nn_active and not old_state:
            self.nn_activation_time = time.time()
            elapsed = self.nn_activation_time - self.start_time
            self.get_logger().info(f'')
            self.get_logger().info('='*70)
            self.get_logger().info(f'🚀 PURE NN ACTIVATED at t={elapsed:.1f}s')
            self.get_logger().info('='*70)
            self.get_logger().info(f'')
            
            # Reset constant counters
            for rid in [1, 2, 3]:
                self.mpc_cmd_constant_count[rid] = 0
    
    def mpc_cmd_callback(self, msg, robot_id):
        new_cmd = msg.linear.x
        
        # Check if command changed
        if self.prev_mpc_cmd[robot_id] is not None:
            if abs(new_cmd - self.prev_mpc_cmd[robot_id]) > 0.001:
                self.mpc_cmd_changes[robot_id] += 1
                self.mpc_cmd_constant_count[robot_id] = 0
            else:
                self.mpc_cmd_constant_count[robot_id] += 1
        
        self.prev_mpc_cmd[robot_id] = new_cmd
        self.latest_mpc_cmd[robot_id] = new_cmd
    
    def nn_motor_callback(self, msg, robot_id):
        self.latest_nn_motor[robot_id] = msg.data
    
    def sent_cmd_callback(self, msg, robot_id):
        self.latest_sent_cmd[robot_id] = msg.data
    
    def print_detailed_status(self):
        now = time.time()
        elapsed = now - self.start_time
        
        print('\n' + '='*70)
        print(f'Time: {elapsed:.1f}s | Pure NN Active: {"YES ✅" if self.nn_active else "NO ⏸️ "}')
        
        if self.nn_active and self.nn_activation_time:
            time_since_nn = now - self.nn_activation_time
            print(f'Time since NN activation: {time_since_nn:.1f}s')
        
        print('-'*70)
        print(f'{"Robot":<8} {"MPC Vel (m/s)":<15} {"Changes":<10} {"Status":<20} {"NN Motor":<15}')
        print('-'*70)
        
        for rid in [1, 2, 3]:
            mpc_vel = self.latest_mpc_cmd[rid]
            changes = self.mpc_cmd_changes[rid]
            const_count = self.mpc_cmd_constant_count[rid]
            
            # Determine status
            if const_count > 20:  # More than 2 seconds constant
                status = "⚠️ CONSTANT!"
            elif const_count > 10:
                status = "⚠️ Stuck?"
            elif changes == 0:
                status = "No data"
            else:
                status = "✅ Changing"
            
            # Parse NN motor command if available
            nn_motor_display = ""
            if self.latest_nn_motor[rid]:
                try:
                    # Parse "FFxxxyyy" format
                    motor_val = int(self.latest_nn_motor[rid][2:5])
                    speed_val = int(self.latest_nn_motor[rid][5:8])
                    nn_motor_display = f"u={motor_val} v={speed_val/1000:.3f}"
                except:
                    nn_motor_display = self.latest_nn_motor[rid][:10]
            
            print(f'R{rid:<7} {mpc_vel:<15.3f} {changes:<10} {status:<20} {nn_motor_display:<15}')
        
        # Check for problems
        if self.nn_active:
            print('\n' + '-'*70)
            print('DIAGNOSTICS:')
            
            all_constant = all(self.mpc_cmd_constant_count[rid] > 20 for rid in [1, 2, 3])
            any_constant = any(self.mpc_cmd_constant_count[rid] > 20 for rid in [1, 2, 3])
            
            if all_constant:
                print('❌ PROBLEM: All MPC commands are CONSTANT! MPC may have stopped updating.')
                print('   → Check if MPC is still running properly')
            elif any_constant:
                constant_robots = [rid for rid in [1, 2, 3] if self.mpc_cmd_constant_count[rid] > 20]
                print(f'⚠️  WARNING: Robot(s) {constant_robots} receiving constant MPC commands')
            else:
                print('✅ MPC commands are changing normally')
            
            # Check if NN is responding to MPC changes
            print('\nCommand Flow Check:')
            for rid in [1, 2, 3]:
                if self.latest_sent_cmd[rid] == self.latest_nn_motor[rid]:
                    print(f'  R{rid}: NN command → Robot ✅')
                else:
                    print(f'  R{rid}: Commands mismatch! Sent: {self.latest_sent_cmd[rid][:8]}... NN: {self.latest_nn_motor[rid][:8]}...')

def main():
    rclpy.init()
    node = EnhancedMPCNNDebugger()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        print('\n\nDebugger stopped by user')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()