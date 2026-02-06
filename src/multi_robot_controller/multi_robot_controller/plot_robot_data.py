#!/usr/bin/env python3
"""
plot_robot_data.py
─────────────────────
Plots speed, headway, and location for 3 robots using the newest log files.
"""

import os
import sys
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from datetime import datetime
import argparse

def find_newest_experiments(log_dir, num_experiments=3):
    """Find the newest experiments (each experiment has files for all 3 robots)."""
    # Find all robot_1 files to get experiment timestamps
    pattern = os.path.join(log_dir, "robot_1_data_*.csv")
    files = glob.glob(pattern)
    
    if not files:
        print("Warning: No log files found")
        return []
    
    # Extract timestamps from filenames
    timestamps = []
    for f in files:
        # Extract timestamp from robot_1_data_YYYYMMDD_HHMMSS.csv
        basename = os.path.basename(f)
        timestamp = basename.replace('robot_1_data_', '').replace('.csv', '')
        timestamps.append(timestamp)
    
    # Sort timestamps in descending order (newest first)
    timestamps.sort(reverse=True)
    
    # Get the newest N experiments
    experiments = []
    for timestamp in timestamps[:min(num_experiments, len(timestamps))]:
        experiment_files = {}
        all_found = True
        
        # Check if files exist for all 3 robots for this timestamp
        for robot_id in [1, 2, 3]:
            filepath = os.path.join(log_dir, f"robot_{robot_id}_data_{timestamp}.csv")
            if os.path.exists(filepath):
                experiment_files[robot_id] = filepath
            else:
                print(f"Warning: Missing file for robot {robot_id} in experiment {timestamp}")
                all_found = False
        
        if all_found:
            experiments.append({
                'timestamp': timestamp,
                'files': experiment_files
            })
    
    return experiments


def calculate_headway(robot_data):
    """Calculate headway between robots."""
    headway_data = {}
    
    # Headway between Robot 1 and Robot 2
    if 1 in robot_data and 2 in robot_data:
        df1 = robot_data[1]
        df2 = robot_data[2]
        
        # Check if we have valid data
        if 'time' not in df1.columns or 'position' not in df1.columns:
            print("Warning: Missing time or position data for robot 1")
            return headway_data
        if 'time' not in df2.columns or 'position' not in df2.columns:
            print("Warning: Missing time or position data for robot 2")
            return headway_data
            
        # Find common time range
        min_time = max(df1['time'].min(), df2['time'].min())
        max_time = min(df1['time'].max(), df2['time'].max())
        
        if min_time >= max_time:
            print("Warning: No overlapping time range for robots 1 and 2")
        else:
            # Interpolate to common time points
            time_points = np.linspace(min_time, max_time, 1000)
            
            pos1_interp = np.interp(time_points, df1['time'].values, df1['position'].values)
            pos2_interp = np.interp(time_points, df2['time'].values, df2['position'].values)
            
            headway_data['1-2'] = {
                'time': time_points,
                'headway': pos1_interp - pos2_interp
            }
    
    # Headway between Robot 2 and Robot 3
    if 2 in robot_data and 3 in robot_data:
        df2 = robot_data[2]
        df3 = robot_data[3]
        
        # Check if we have valid data
        if 'time' not in df2.columns or 'position' not in df2.columns:
            print("Warning: Missing time or position data for robot 2")
            return headway_data
        if 'time' not in df3.columns or 'position' not in df3.columns:
            print("Warning: Missing time or position data for robot 3")
            return headway_data
            
        min_time = max(df2['time'].min(), df3['time'].min())
        max_time = min(df2['time'].max(), df3['time'].max())
        
        if min_time >= max_time:
            print("Warning: No overlapping time range for robots 2 and 3")
        else:
            time_points = np.linspace(min_time, max_time, 1000)
            
            pos2_interp = np.interp(time_points, df2['time'].values, df2['position'].values)
            pos3_interp = np.interp(time_points, df3['time'].values, df3['position'].values)
            
            headway_data['2-3'] = {
                'time': time_points,
                'headway': pos2_interp - pos3_interp
            }
    
    return headway_data

def plot_robot_data(robot_data, headway_data, experiment_info=""):
    """Create comprehensive plots for robot data."""
    
    fig = plt.figure(figsize=(15, 12))
    
    # Plot 1: Speed over time
    ax1 = plt.subplot(3, 1, 1)
    colors = {1: 'green', 2: 'red', 3: 'blue'}
    
    for robot_id, df in robot_data.items():
        if df is not None and 'time' in df.columns and 'speed' in df.columns:
            ax1.plot(df['time'].values, df['speed'].values, 
                    label=f'Robot {robot_id}', 
                    color=colors[robot_id], 
                    alpha=0.8, 
                    linewidth=1.5)
    
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Speed (m/s)')
    ax1.set_title('Robot Speeds Over Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Position over time
    ax2 = plt.subplot(3, 1, 2)
    
    for robot_id, df in robot_data.items():
        if df is not None and 'time' in df.columns and 'position' in df.columns:
            ax2.plot(df['time'].values, df['position'].values, 
                    label=f'Robot {robot_id}', 
                    color=colors[robot_id], 
                    alpha=0.8, 
                    linewidth=1.5)
    
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Position (m)')
    ax2.set_title('Robot Positions Over Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Headway over time
    ax3 = plt.subplot(3, 1, 3)
    
    if '1-2' in headway_data:
        ax3.plot(headway_data['1-2']['time'], 
                headway_data['1-2']['headway'], 
                label='Headway R1-R2', 
                color='orange', 
                alpha=0.8, 
                linewidth=1.5)
    
    if '2-3' in headway_data:
        ax3.plot(headway_data['2-3']['time'], 
                headway_data['2-3']['headway'], 
                label='Headway R2-R3', 
                color='purple', 
                alpha=0.8, 
                linewidth=1.5)
    
    # Add reference lines for desired and minimum headway
    ax3.axhline(y=0.95, color='green', linestyle='--', alpha=0.5, label='Desired Headway (0.95m)')
    ax3.axhline(y=0.30, color='red', linestyle='--', alpha=0.5, label='Min Headway (0.30m)')
    
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Headway (m)')
    ax3.set_title('Headway Between Robots')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    plt.suptitle(f'Multi-Robot System Analysis\n{experiment_info}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    return fig

def create_summary_statistics(robot_data, headway_data):
    """Generate summary statistics for the experiment."""
    stats = {}
    
    for robot_id, df in robot_data.items():
        if df is not None and 'speed' in df.columns:
            stats[f'Robot_{robot_id}'] = {
                'max_speed': df['speed'].max(),
                'avg_speed': df['speed'].mean(),
                'min_speed': df['speed'].min(),
                'total_distance': df['position'].max() - df['position'].min() if 'position' in df.columns else 0
            }
    
    if '1-2' in headway_data:
        headway_vals = headway_data['1-2']['headway']
        if not np.all(np.isnan(headway_vals)):
            stats['Headway_1-2'] = {
                'max': np.nanmax(headway_vals),
                'min': np.nanmin(headway_vals),
                'avg': np.nanmean(headway_vals)
            }
    
    if '2-3' in headway_data:
        headway_vals = headway_data['2-3']['headway']
        if not np.all(np.isnan(headway_vals)):
            stats['Headway_2-3'] = {
                'max': np.nanmax(headway_vals),
                'min': np.nanmin(headway_vals),
                'avg': np.nanmean(headway_vals)
            }
    
    return stats

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Plot robot data from experiments')
    parser.add_argument('--set', type=int, default=1,
                        help='Which set of 3 experiments to plot (1=newest 3, 2=second newest 3, etc.)')
    parser.add_argument('--save', action='store_true',
                        help='Save plots to data/plot folder instead of displaying')
    args = parser.parse_args()
    
    # Determine log directory
    possible_dirs = [
        Path(__file__).parent.parent / 'data' / 'logs',
        Path.home() / 'PERL' / 'src' / 'multi_robot_controller' / 'data' / 'logs',
        Path.cwd() / 'data' / 'logs',
        Path('/home/cats/PERL/src/multi_robot_controller/data/logs')
    ]
    
    log_dir = None
    for d in possible_dirs:
        if d.exists():
            log_dir = d
            break
    
    if not log_dir:
        print("Error: Could not find log directory")
        sys.exit(1)
    
    print(f"Using log directory: {log_dir}")
    
    # Find all experiments and select the requested set
    all_experiments = find_newest_experiments(str(log_dir), num_experiments=args.set * 3)
    
    # Select the requested set of 3 experiments
    start_idx = (args.set - 1) * 3
    end_idx = start_idx + 3
    
    if len(all_experiments) < end_idx:
        print(f"Error: Not enough experiments for set {args.set}")
        print(f"Found {len(all_experiments)} experiments total, need at least {end_idx}")
        sys.exit(1)
    
    experiments = all_experiments[start_idx:end_idx]
    
    if not experiments:
        print("Error: No complete experiments found")
        sys.exit(1)
    
    print(f"\nUsing experiment set {args.set} (experiments {start_idx+1}-{end_idx} from newest):")
    for exp in experiments:
        print(f"  - Experiment {exp['timestamp']}")
    
    # Process each experiment and combine data
    all_robot_data = {1: [], 2: [], 3: []}
    
    for exp in experiments:
        print(f"\nLoading experiment {exp['timestamp']}...")
        for robot_id, filepath in exp['files'].items():
            try:
                df = pd.read_csv(filepath)
                # Convert timestamp to relative time
                if 't' in df.columns and not df.empty:
                    # Add experiment offset to distinguish between experiments
                    exp_idx = experiments.index(exp)
                    time_offset = exp_idx * 1000  # Separate experiments by 1000s
                    df['time'] = df['t'] - df['t'].iloc[0] + time_offset
                    df['experiment'] = exp['timestamp']
                    all_robot_data[robot_id].append(df)
                    print(f"  - Loaded robot {robot_id}: {len(df)} samples")
            except Exception as e:
                print(f"  - Error loading robot {robot_id}: {e}")
    
    # Combine data for each robot across experiments
    robot_data = {}
    for robot_id, dfs in all_robot_data.items():
        if dfs:
            robot_data[robot_id] = pd.concat(dfs, ignore_index=True)
            # Reset time to start from 0
            if 'time' in robot_data[robot_id].columns:
                robot_data[robot_id]['time'] = robot_data[robot_id]['time'] - robot_data[robot_id]['time'].min()
    
    if not robot_data:
        print("Error: Could not load data for any robot")
        sys.exit(1)
    
    # Use only the newest experiment for plotting (to avoid confusion)
    newest_exp = experiments[0]
    single_exp_data = {}
    
    for robot_id, filepath in newest_exp['files'].items():
        try:
            df = pd.read_csv(filepath)
            if 't' in df.columns and not df.empty:
                df['time'] = df['t'] - df['t'].iloc[0]
                single_exp_data[robot_id] = df
        except Exception as e:
            print(f"Error loading robot {robot_id} from newest experiment: {e}")
    
    # Calculate headway using the newest experiment data
    headway_data = calculate_headway(single_exp_data)
    
    # Generate experiment info
    timestamp = newest_exp['timestamp']
    
    try:
        dt = datetime.strptime(timestamp, '%Y%m%d_%H%M%S')
        experiment_info = f"Experiment: {dt.strftime('%Y-%m-%d %H:%M:%S')}"
    except:
        try:
            dt = datetime.strptime(timestamp, '%Y%m%d')
            experiment_info = f"Experiment Date: {dt.strftime('%Y-%m-%d')}"
        except:
            experiment_info = f"Timestamp: {timestamp}"
    
    # Create plots using the newest experiment data
    fig = plot_robot_data(single_exp_data, headway_data, experiment_info)
    
    # Calculate and print statistics
    stats = create_summary_statistics(single_exp_data, headway_data)
    
    print("\n" + "="*60)
    print("EXPERIMENT SUMMARY STATISTICS")
    print("="*60)
    
    for key, values in stats.items():
        print(f"\n{key}:")
        for stat_name, stat_value in values.items():
            print(f"  {stat_name}: {stat_value:.4f}")
    
    # Save or show plot
    if args.save:
        # Create output directory
        plot_dir = log_dir.parent / 'plot'
        plot_dir.mkdir(exist_ok=True)
        
        # Generate filename with set number and timestamp
        plot_filename = f"robot_analysis_set{args.set}_{timestamp}.png"
        plot_path = plot_dir / plot_filename
        
        # Save figure
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {plot_path}")
        plt.close(fig)
    else:
        # Show plot
        plt.show()

if __name__ == "__main__":
    main()