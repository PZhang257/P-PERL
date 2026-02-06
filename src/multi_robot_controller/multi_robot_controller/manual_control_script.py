#!/usr/bin/env python3
"""
Manual Control Script for RCTB Platform
Easy commands to start/stop the multi-robot system
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
import sys
import time

class ManualControlNode(Node):
    def __init__(self):
        super().__init__('manual_control')
        
        # Publishers
        self.manual_start_pub = self.create_publisher(Bool, '/system/manual_start', 10)
        
        # Subscriber to monitor system status
        self.status_sub = self.create_subscription(
            String, '/system/status', self.status_callback, 10)
        
        self.current_status = "unknown"
        
        # Wait a moment for connections
        time.sleep(1.0)
    
    def status_callback(self, msg):
        """Monitor system status"""
        self.current_status = msg.data
    
    def send_start_command(self):
        """Send start command to system"""
        msg = Bool()
        msg.data = True
        self.manual_start_pub.publish(msg)
        self.get_logger().info('🚀 START command sent!')
    
    def send_stop_command(self):
        """Send stop command to system"""
        msg = Bool()
        msg.data = False
        self.manual_start_pub.publish(msg)
        self.get_logger().info('🛑 STOP command sent!')
    
    def show_status(self):
        """Show current system status"""
        status_messages = {
            "waiting_for_robots": "⏳ Waiting for robot connections",
            "all_connected": "🔗 All robots connected",
            "ready_to_start": "✅ Ready to start - awaiting command",
            "running": "🏃 System running",
            "unknown": "❓ Status unknown"
        }
        
        status_msg = status_messages.get(self.current_status, f"Status: {self.current_status}")
        self.get_logger().info(f'📊 {status_msg}')

def main():
    rclpy.init()
    
    if len(sys.argv) < 2:
        print("🎮 RCTB Manual Control")
        print("=" * 40)
        print("Usage:")
        print("  python3 manual_control.py start   # Start the system")
        print("  python3 manual_control.py stop    # Stop the system") 
        print("  python3 manual_control.py status  # Check system status")
        print("\nOr use ROS commands directly:")
        print("  ros2 run multi_robot_controller manual_control_node start")
        print("  ros2 run multi_robot_controller manual_control_node stop")
        print("  ros2 run multi_robot_controller manual_control_node status")
        return
    
    command = sys.argv[1].lower()
    
    control_node = ManualControlNode()
    
    try:
        if command == 'start':
            control_node.get_logger().info('🚀 Sending START command...')
            control_node.send_start_command()
            time.sleep(1.0)  # Wait for response
            control_node.show_status()
            
        elif command == 'stop':
            control_node.get_logger().info('🛑 Sending STOP command...')
            control_node.send_stop_command()
            time.sleep(1.0)  # Wait for response
            control_node.show_status()
            
        elif command == 'status':
            control_node.get_logger().info('📊 Checking system status...')
            time.sleep(1.0)  # Wait for status update
            control_node.show_status()
            
        else:
            control_node.get_logger().error(f'❌ Unknown command: {command}')
            print("Valid commands: start, stop, status")
    
    except KeyboardInterrupt:
        pass
    finally:
        control_node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()