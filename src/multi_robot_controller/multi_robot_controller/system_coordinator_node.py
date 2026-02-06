#!/usr/bin/env python3
"""
Modified System Coordinator Node - Manual Start Version
Waits for all robot connections, then waits for manual start command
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
        self.ready_to_start = False  # NEW: Ready but waiting for command
        
        # Publishers to control system components
        self.start_control_pub = self.create_publisher(Bool, '/system/start_control', 10)
        self.start_logging_pub = self.create_publisher(Bool, '/system/start_logging', 10)
        self.system_status_pub = self.create_publisher(String, '/system/status', 10)
        
        # NEW: Subscribe to manual start command
        self.manual_start_sub = self.create_subscription(
            Bool, '/system/manual_start', self.manual_start_callback, 10)
        
        # Subscribers to monitor robot connections
        for robot_id in [1, 2, 3]:
            self.create_subscription(
                String, f'/robot_{robot_id}/connection_status',
                lambda msg, rid=robot_id: self.connection_callback(msg, rid), 10)
        
        # Timer to check system status and publish status
        self.status_timer = self.create_timer(1.0, self.update_system_status)
        
        self.get_logger().info('🚀 System Coordinator initialized (Manual Start Mode)')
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
                # If we were ready to start, go back to waiting
                if self.ready_to_start:
                    self.ready_to_start = False
    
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
        
        # NEW LOGIC: Check if ready to start (all connected but not yet started)
        if all_connected and not self.ready_to_start and not self.system_running:
            self.ready_to_start = True
            self.get_logger().info('🎉 ALL ROBOTS CONNECTED!')
            self.get_logger().info('⏳ System ready to start - waiting for manual start command...')
            self.get_logger().info('💡 Send command: ros2 topic pub --once /system/manual_start std_msgs/msg/Bool "data: true"')
        
        # If robot disconnected while ready or running
        elif not all_connected and (self.ready_to_start or self.system_running):
            if self.system_running:
                self.stop_system()
            self.ready_to_start = False
        
        # Publish current system status
        self.publish_system_status()
    
    def manual_start_callback(self, msg):
        """Handle manual start command"""
        if msg.data and self.ready_to_start and not self.system_running:
            self.get_logger().info('🚀 MANUAL START COMMAND RECEIVED!')
            self.start_system()
        elif msg.data and self.system_running:
            self.get_logger().warn('⚠️  System is already running!')
        elif msg.data and not self.ready_to_start:
            self.get_logger().warn('⚠️  Cannot start - not all robots connected!')
        elif not msg.data and self.system_running:
            self.get_logger().info('🛑 MANUAL STOP COMMAND RECEIVED!')
            self.stop_system()
    
    def start_system(self):
        """Start the complete multi-robot system"""
        self.get_logger().info('🎯 STARTING MULTI-ROBOT SYSTEM...')
        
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
        self.ready_to_start = False  # No longer waiting
        self.get_logger().info('✅ SYSTEM FULLY OPERATIONAL!')
        self.get_logger().info('🎯 Control algorithm is now managing all robots')
    
    def stop_system(self):
        """Stop the system"""
        if self.system_running:
            self.get_logger().warn('⚠️  Stopping system...')
            
            # Create stop signal
            stop_msg = Bool()
            stop_msg.data = False
            
            # Stop all components
            self.start_control_pub.publish(stop_msg)
            self.start_logging_pub.publish(stop_msg)
            
            self.system_running = False
            self.get_logger().info('🛑 System stopped safely')
            
            # Check if we can go back to ready state
            if all(self.robot_connections.values()):
                self.ready_to_start = True
                self.get_logger().info('⏳ Ready to start again - waiting for manual command...')
            else:
                self.get_logger().info('⏳ Waiting for all robots to reconnect...')
    
    def publish_system_status(self):
        """Publish current system status for other nodes"""
        status_msg = String()
        
        if self.system_running:
            status_msg.data = "running"
        elif self.ready_to_start:
            status_msg.data = "ready_to_start"  # NEW STATUS
        elif all(self.robot_connections.values()):
            status_msg.data = "all_connected"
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