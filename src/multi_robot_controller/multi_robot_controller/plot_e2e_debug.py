#!/usr/bin/env python3
"""
Plot E2E debug signals from the latest logged CSV for a robot.

Shows:
- Motor commands: u_e2e (NN) vs u_phys_baseline (A*v+B) vs u_sent_physical
- Speeds: speed (measured) vs v_physical (from u) vs v_pred_nn (NN)

Usage:
  ros2 run multi_robot_controller plot_e2e_debug -- 1
  ros2 run multi_robot_controller plot_e2e_debug -- 2 /path/to/file.csv
"""
import argparse
import glob
import os
import pandas as pd
import matplotlib.pyplot as plt


def latest_csv(robot_id: int) -> str:
    base = os.path.expanduser('~/PERL/src/multi_robot_controller/data/logs')
    patt = os.path.join(base, f'robot_{robot_id}_data_*.csv')
    files = sorted(glob.glob(patt))
    if not files:
        raise FileNotFoundError(f'No CSV found for robot_{robot_id} under {base}')
    return files[-1]


def plot_file(path: str):
    df = pd.read_csv(path)
    # Make columns robustly present
    for c in [
        'u_e2e', 'u_phys_baseline', 'u_sent_physical',
        'speed', 'v_physical', 'v_pred_nn', 'command', 'corrected_command'
    ]:
        if c not in df.columns:
            df[c] = float('nan')

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    fig.suptitle(os.path.basename(path))

    ax1.plot(df['u_e2e'], label='u_e2e (NN)', lw=1.2)
    ax1.plot(df['u_phys_baseline'], label='u_phys_baseline (A*v+B)', lw=1.2)
    ax1.plot(df['u_sent_physical'], label='u_sent_physical (sent)', lw=1.2, alpha=0.7)
    ax1.set_ylabel('Motor command u')
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc='best')

    ax2.plot(df['speed'], label='speed (measured)', lw=1.2)
    ax2.plot(df['v_physical'], label='v_physical = (u-B)/A', lw=1.2)
    ax2.plot(df['v_pred_nn'], label='v_pred_nn (NN)', lw=1.2)
    ax2.plot(df['command'], label='v_cmd (MPC)', lw=1.2, alpha=0.7)
    ax2.plot(df['corrected_command'], label='corrected_cmd_vel', lw=1.2, alpha=0.7)
    ax2.set_ylabel('Speed (m/s)')
    ax2.set_xlabel('Samples')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='best')

    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('robot_id', type=int, help='Robot ID: 1, 2, or 3')
    parser.add_argument('csv', nargs='?', help='Optional CSV path (defaults to latest)')
    args = parser.parse_args()

    path = args.csv if args.csv else latest_csv(args.robot_id)
    plot_file(path)


if __name__ == '__main__':
    main()

