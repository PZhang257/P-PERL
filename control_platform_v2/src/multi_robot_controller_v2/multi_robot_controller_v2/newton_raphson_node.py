#!/usr/bin/env python3
"""
Newton-Raphson Optimization Node
Sits between residual learning and robot interface to iteratively optimize commands
based on actual robot feedback.

Activates after 110 seconds (after residual learning completes training)
"""
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String
from geometry_msgs.msg import Twist
import time

class NewtonRaphsonNode(Node):
    def __init__(self):
        super().__init__('newton_raphson_node')
        
        # Control parameters
        self.max_iterations = 3
        self.convergence_threshold = 0.01  # 1 cm/s
        self.default_sensitivity = 0.8
        self.startup_delay = 110.0  # Activate after residual learning
        
        # State for each robot
        self.robot_states = {}
        for robot_id in [1, 2, 3]:
            self.robot_states[robot_id] = {
                'target_speed': 0.0,
                'current_cmd': 0.0,
                'last_cmd': 0.0,
                'actual_speed': 0.0,
                'last_actual': 0.0,
                'iteration': 0,
                'active': False
            }
        
        # System state
        self.system_active = False
        self.newton_active = False
        self.start_time = None
        
        # Publishers for final commands
        self.final_cmd_pubs = {}
        for rid in [1, 2, 3]:
            self.final_cmd_pubs[rid] = self.create_publisher(
                Twist, f'/robot_{rid}/final_cmd_vel', 10)
        
        # Subscribe to corrected commands from residual learning
        for rid in [1, 2, 3]:
            self.create_subscription(
                Twist, f'/robot_{rid}/corrected_cmd_vel',
                lambda msg, r=rid: self.corrected_cmd_callback(msg, r), 10)
        
        # Subscribe to actual speeds for feedback
        for rid in [1, 2, 3]:
            self.create_subscription(
                Float64, f'/robot_{rid}/actual_speed',
                lambda msg, r=rid: self.actual_speed_callback(msg, r), 10)
        
        # Subscribe to learning status
        self.create_subscription(
            String, '/learning/status',
            self.learning_status_callback, 10)
        
        # Timer for Newton-Raphson updates (20Hz to match robot communication)
        self.update_timer = self.create_timer(0.05, self.newton_update)
        
        # Status publisher
        self.status_pub = self.create_publisher(String, '/newton/status', 10)
        self.status_timer = self.create_timer(5.0, self.publish_status)
        
        self.get_logger().info('Newton-Raphson Node initialized')
    
    def learning_status_callback(self, msg):
        """Monitor learning status and activate after training"""
        if msg.data == "correcting" and not self.newton_active:
            self.newton_active = True
            self.start_time = time.time()
            self.get_logger().info('✅ Newton-Raphson optimization activated!')
            
            # Activate all robots
            for rid in [1, 2, 3]:
                self.robot_states[rid]['active'] = True
    
    def corrected_cmd_callback(self, msg, robot_id):
        """Receive corrected commands from residual learning"""
        state = self.robot_states[robot_id]
        new_target = msg.linear.x
        
        # If target changed significantly, reset iterations
        if abs(new_target - state['target_speed']) > 0.01:
            state['target_speed'] = new_target
            state['current_cmd'] = new_target  # Initial guess
            state['iteration'] = 0
            
            # Pass through if Newton not active yet
            if not self.newton_active:
                self.final_cmd_pubs[robot_id].publish(msg)
    
    def actual_speed_callback(self, msg, robot_id):
        """Update actual speed feedback"""
        state = self.robot_states[robot_id]
        state['actual_speed'] = msg.data
    
    def newton_update(self):
        """Main Newton-Raphson update loop"""
        if not self.newton_active:
            return
        
        for robot_id in [1, 2, 3]:
            state = self.robot_states[robot_id]
            
            if not state['active'] or state['target_speed'] < 0.01:
                continue
            
            # Calculate error
            error = state['target_speed'] - state['actual_speed']
            
            # Check convergence
            if abs(error) < self.convergence_threshold:
                continue
            
            # Check iteration limit
            if state['iteration'] >= self.max_iterations:
                continue
            
            # Calculate sensitivity (gradient)
            sensitivity = self.calculate_sensitivity(robot_id)
            
            # Newton-Raphson update
            if abs(sensitivity) > 0.1:  # Avoid division by small numbers
                new_cmd = state['current_cmd'] + error / sensitivity
            else:
                # Fallback: proportional adjustment
                new_cmd = state['current_cmd'] + error * 0.5
            
            # Clamp to valid range
            new_cmd = max(0.0, min(1.0, new_cmd))
            
            # Update state
            state['last_actual'] = state['actual_speed']
            state['last_cmd'] = state['current_cmd']
            state['current_cmd'] = new_cmd
            state['iteration'] += 1
            
            # Publish updated command
            final_msg = Twist()
            final_msg.linear.x = new_cmd
            final_msg.angular.z = 0.0
            self.final_cmd_pubs[robot_id].publish(final_msg)
            
            # Debug logging
            if state['iteration'] == 1 or abs(error) > 0.05:
                self.get_logger().debug(
                    f'Robot {robot_id}: Target={state["target_speed"]:.3f}, '
                    f'Actual={state["actual_speed"]:.3f}, Error={error:.3f}, '
                    f'Sensitivity={sensitivity:.3f}, NewCmd={new_cmd:.3f}, '
                    f'Iter={state["iteration"]}'
                )
    
    def calculate_sensitivity(self, robot_id):
        """Calculate sensitivity (gradient) from recent command-speed history"""
        state = self.robot_states[robot_id]
        
        # Need at least one previous measurement
        if state['last_cmd'] == 0.0 or state['iteration'] == 0:
            return self.default_sensitivity
        
        # Calculate finite difference gradient
        d_speed = state['actual_speed'] - state['last_actual']
        d_cmd = state['current_cmd'] - state['last_cmd']
        
        # Avoid division by zero
        if abs(d_cmd) < 0.001:
            return self.default_sensitivity
        
        sensitivity = d_speed / d_cmd
        
        # Sanity check - sensitivity should be positive
        if sensitivity <= 0:
            return self.default_sensitivity
        
        # Clamp to reasonable range
        return max(0.1, min(2.0, sensitivity))
    
    def publish_status(self):
        """Publish Newton-Raphson status"""
        status_msg = String()
        
        if not self.newton_active:
            status_msg.data = "waiting"
        else:
            active_robots = sum(1 for s in self.robot_states.values() if s['iteration'] > 0)
            avg_error = sum(abs(s['target_speed'] - s['actual_speed']) 
                          for s in self.robot_states.values()) / 3
            status_msg.data = f"active (robots: {active_robots}, avg_error: {avg_error:.3f})"
        
        self.status_pub.publish(status_msg)

def main():
    rclpy.init()
    node = NewtonRaphsonNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()