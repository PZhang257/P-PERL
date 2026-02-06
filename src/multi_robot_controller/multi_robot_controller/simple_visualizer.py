#!/usr/bin/env python3
"""
Simple Data Visualizer - Just plots basic robot data
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from collections import deque
import threading
import time

class SimpleVisualizerNode(Node):
    def __init__(self):
        super().__init__('simple_visualizer')
        
        # Data storage
        self.robot_data = {
            1: {'speed': deque(maxlen=200), 'time': deque(maxlen=200)},
            2: {'speed': deque(maxlen=200), 'time': deque(maxlen=200)},
            3: {'speed': deque(maxlen=200), 'time': deque(maxlen=200)}
        }
        
        self.start_time = time.time()
        
        # Subscribe to robot speeds
        for rid in [1, 2, 3]:
            self.create_subscription(
                Float64, f'/robot_{rid}/actual_speed',
                lambda msg, r=rid: self.speed_callback(msg, r), 10)
        
        # Create plot
        plt.ion()
        self.fig, self.ax = plt.subplots(1, 1, figsize=(10, 6))
        self.ax.set_title('Robot Speeds')
        self.ax.set_xlabel('Time (s)')
        self.ax.set_ylabel('Speed (m/s)')
        self.ax.grid(True)
        
        # Timer to update plots
        self.create_timer(0.5, self.update_plot)
        
        self.get_logger().info('Simple Visualizer initialized')
    
    def speed_callback(self, msg, robot_id):
        current_time = time.time() - self.start_time
        self.robot_data[robot_id]['speed'].append(msg.data)
        self.robot_data[robot_id]['time'].append(current_time)
    
    def update_plot(self):
        try:
            self.ax.clear()
            self.ax.set_title('Robot Speeds')
            self.ax.set_xlabel('Time (s)')
            self.ax.set_ylabel('Speed (m/s)')
            self.ax.grid(True)
            
            colors = ['blue', 'red', 'green']
            for i, rid in enumerate([1, 2, 3]):
                if len(self.robot_data[rid]['speed']) > 0:
                    self.ax.plot(
                        list(self.robot_data[rid]['time']),
                        list(self.robot_data[rid]['speed']),
                        color=colors[i],
                        label=f'Robot {rid}',
                        linewidth=2
                    )
            
            self.ax.legend()
            plt.draw()
            plt.pause(0.001)
        except Exception as e:
            self.get_logger().debug(f'Plot error: {e}')

def main():
    rclpy.init()
    node = SimpleVisualizerNode()
    
    try:
        plt.show(block=False)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        plt.close('all')
        if node:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

if __name__ == '__main__':
    main()