#!/usr/bin/env python3
"""
System Coordinator Node
Manages the complete multi-robot system startup and coordination
Waits for all robot connections before starting control algorithms
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool, String
import time

class SystemCoordinatorNode(Node):
    def __init__(self):
        super().__init__('system_coordinator')
        
        # Track robot connection status
        self.robot_connections = {1: False, 2: False, 3: False}
        
        # System state
        self.all_robots_connected = False
        self.system_running = False
        
        # Publishers to control system components
        self.start_control_pub = self.create_publisher(Bool, '/system/start_control', 10)
        self.start_logging_pub = self.create_publisher(Bool, '/system/start_logging', 10)
        self.system_status_pub = self.create_publisher(String, '/system/status', 10)
        
        # Subscribers to monitor robot connections
        for robot_id in [1, 2, 3]:
            self.create_subscription(
                String, f'/robot_{robot_id}/connection_status',
                lambda msg, rid=robot_id: self.connection_callback(msg, rid), 10)
        
        # Timer to check system status and publish status
        self.status_timer = self.create_timer(1.0, self.update_system_status)
        
        self.get_logger().info('🚀 System Coordinator initialized')
        self.get_logger().info('📋 Waiting for all robots to connect...')
        self.print_connection_status()
    
    def connection_callback(self, msg, robot_id):
        """Handle robot connection status updates"""
        if msg.data == "connected":
            if not self.robot_connections[robot_id]:
                self.robot_connections[robot_id] = True
                self.get_logger().info(f'✅ Robot {robot_id} connected!')
                self.print_connection_status()
        elif msg.data == "disconnected":
            if self.robot_connections[robot_id]:
                self.robot_connections[robot_id] = False
                self.get_logger().warn(f'❌ Robot {robot_id} disconnected!')
                self.print_connection_status()
                # If system was running and robot disconnects, stop system
                if self.system_running:
                    self.stop_system()
    
    def print_connection_status(self):
        """Print current connection status with emoji indicators"""
        status_parts = []
        for robot_id in [1, 2, 3]:
            status = "✅" if self.robot_connections[robot_id] else "⏳"
            status_parts.append(f"Robot {robot_id}: {status}")
        
        status_msg = "📊 Connection Status: " + "  ".join(status_parts)
        self.get_logger().info(status_msg)
    
    def update_system_status(self):
        """Update system status and manage state transitions"""
        all_connected = all(self.robot_connections.values())
        
        # State transition: All connected -> Start system
        if all_connected and not self.system_running:
            self.start_system()
        
        # State transition: Robot disconnected -> Stop system
        elif not all_connected and self.system_running:
            self.stop_system()
        
        # Publish current system status
        self.publish_system_status()
    
    def start_system(self):
        """Start the complete multi-robot system"""
        self.get_logger().info('🎉 ALL ROBOTS CONNECTED! Starting system...')
        
        # Create start signal
        start_msg = Bool()
        start_msg.data = True
        
        # Start components in sequence
        self.get_logger().info('📊 Starting data logger...')
        self.start_logging_pub.publish(start_msg)
        time.sleep(0.5)
        
        self.get_logger().info('🧠 Starting control algorithm...')
        self.start_control_pub.publish(start_msg)
        
        self.system_running = True
        self.get_logger().info('✅ SYSTEM FULLY OPERATIONAL!')
        self.get_logger().info('🎯 Control algorithm is now managing all robots')
    
    def stop_system(self):
        """Stop the system due to robot disconnection"""
        if self.system_running:
            self.get_logger().warn('⚠️  Robot disconnected! Stopping system for safety...')
            
            # Create stop signal
            stop_msg = Bool()
            stop_msg.data = False
            
            # Stop all components
            self.start_control_pub.publish(stop_msg)
            self.start_logging_pub.publish(stop_msg)
            
            self.system_running = False
            self.get_logger().info('🛑 System stopped safely')
            self.get_logger().info('⏳ Waiting for all robots to reconnect...')
    
    def publish_system_status(self):
        """Publish current system status for other nodes"""
        status_msg = String()
        
        if self.system_running:
            status_msg.data = "running"
        elif all(self.robot_connections.values()):
            status_msg.data = "ready"
        else:
            status_msg.data = "waiting_for_robots"
        
        self.system_status_pub.publish(status_msg)

def main():
    rclpy.init()
    
    coordinator = SystemCoordinatorNode()
    
    try:
        rclpy.spin(coordinator)
    except KeyboardInterrupt:
        pass
    finally:
        coordinator.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()