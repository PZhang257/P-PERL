MPC-Only Platform
=================

This duplicate runs the residual (PERL) platform in MPC-only mode without any learning nodes. It uses a dedicated robot interface that maps MPC `/robot_X/cmd_vel` into motor command strings directly.

How to run
- Terminal 1:
  - `./PERL/MPC_Only/run.sh`
- After all robots show connected, start the system (manual start mode):
  - `ros2 run multi_robot_controller manual_control_node start`
  - Or: `ros2 topic pub --once /system/manual_start std_msgs/Bool '{data: true}'`

Notes
- The original platform remains unchanged. This adds:
  - `robot_interface_node_mpc_only` executable
  - `launch_multi_robot_mpc_only.py` launch file
- If you change the MPC sample time `DT`, keep the system control timer at 0.1 s in sync.

