# Newton-Raphson Integration Guide

## Overview
The Newton-Raphson optimization node works alongside the residual learning node to provide iterative command optimization based on real-time robot feedback.

## Architecture
```
MPC → residual_learning → newton_raphson → robot_interface
         ↓                      ↑
    corrected_cmd_vel      actual_speed
         ↓                      ↑
    final_cmd_vel          (feedback)
```

## How It Works

1. **First 10 seconds**: System startup, no corrections
2. **10-110 seconds**: Residual learning collects data and trains
3. **After 110 seconds**: Both residual learning AND Newton-Raphson activate
   - Residual learning predicts systematic errors (battery, wear, etc.)
   - Newton-Raphson iteratively optimizes to achieve the corrected target

## Building and Running

1. Build the package:
```bash
cd ~/PERL
colcon build --packages-select multi_robot_controller
source install/setup.bash
```

2. Launch with Newton-Raphson:
```bash
ros2 launch multi_robot_controller launch_multi_robot_newton.py
```

3. Launch without Newton-Raphson (original behavior):
```bash
ros2 launch multi_robot_controller launch_multi_robot_newton.py use_learning:=false
```

## Key Features

- **Minimal code changes**: Only adds one subscription to robot_interface_node
- **Backward compatible**: System works exactly as before if Newton node isn't running
- **Real-time optimization**: Runs at 20Hz to match robot communication
- **Automatic activation**: Starts after residual learning completes training
- **Per-robot optimization**: Each robot has independent Newton-Raphson state

## Monitoring

Check Newton-Raphson status:
```bash
ros2 topic echo /newton/status
```

Check if final commands are being published:
```bash
ros2 topic echo /robot_1/final_cmd_vel
```

## Algorithm Details

Newton-Raphson iteratively solves: `f(u) = actual_speed(u) - target_speed = 0`

For each iteration:
1. Send command `u`
2. Measure actual speed
3. Calculate error and sensitivity
4. Update: `u_new = u - error/sensitivity`
5. Repeat until convergence (typically 2-3 iterations)

## Safety Features

- Maximum 3 iterations per target to prevent oscillation
- Commands clamped to [0, 1] m/s range
- Convergence threshold: 0.01 m/s (1 cm/s)
- Fallback to proportional control if sensitivity is too low