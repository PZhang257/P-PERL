#!/usr/bin/env python3
"""
Check if Pure NN commands are being logged
"""
import pandas as pd
import sys
import os
from glob import glob

def check_commands(file_path):
    """Check commands in CSV file"""
    print(f"\n{'='*60}")
    print(f"Analyzing: {os.path.basename(file_path)}")
    print('='*60)
    
    # Load data
    df = pd.read_csv(file_path)
    
    if len(df) == 0:
        print("No data in file!")
        return
    
    # Calculate time from start
    df['time_from_start'] = df['t'] - df['t'].iloc[0]
    
    # Check overall data
    print(f"Total rows: {len(df)}")
    print(f"Time span: {df['time_from_start'].iloc[0]:.1f}s to {df['time_from_start'].iloc[-1]:.1f}s")
    
    # Check corrected_command column
    corrected_data = df['corrected_command'].dropna()
    print(f"\nCorrected command statistics:")
    print(f"  - Non-null values: {len(corrected_data)}")
    print(f"  - Percentage filled: {len(corrected_data)/len(df)*100:.1f}%")
    
    # Check data after NN takeover (110s)
    nn_takeover_time = 110.0
    after_takeover = df[df['time_from_start'] >= nn_takeover_time]
    
    print(f"\nAfter NN takeover ({nn_takeover_time}s):")
    print(f"  - Total rows: {len(after_takeover)}")
    
    if len(after_takeover) > 0:
        # Check commands after takeover
        mpc_cmds = after_takeover['command'].dropna()
        corrected_cmds = after_takeover['corrected_command'].dropna()
        
        print(f"  - MPC commands: {len(mpc_cmds)}")
        print(f"  - Corrected commands: {len(corrected_cmds)}")
        
        # Sample data after takeover
        print(f"\nSample data after {nn_takeover_time}s:")
        sample_start = after_takeover.index[0]
        sample_end = min(sample_start + 20, after_takeover.index[-1])
        
        for idx in range(sample_start, sample_end):
            if idx in df.index:
                row = df.loc[idx]
                time = row['time_from_start']
                mpc_cmd = row['command'] if pd.notna(row['command']) else 'NaN'
                corr_cmd = row['corrected_command'] if pd.notna(row['corrected_command']) else 'NaN'
                sent_cmd = row['sent_command'] if pd.notna(row['sent_command']) else 'NaN'
                
                print(f"  t={time:6.1f}s: MPC={mpc_cmd:7.4f}, Corrected={corr_cmd:7}, Sent={sent_cmd}")
        
        # Check if corrected commands appear later
        if len(corrected_cmds) == 0:
            print("\n⚠️  NO corrected commands found after NN takeover!")
            print("    This suggests the NN commands are not being logged properly")
        else:
            print(f"\n✓ Found {len(corrected_cmds)} corrected commands after takeover")
            print("\nFirst few corrected commands:")
            for i, (idx, val) in enumerate(corrected_cmds.head(5).items()):
                time = df.loc[idx, 'time_from_start']
                mpc = df.loc[idx, 'command']
                print(f"  t={time:.1f}s: MPC={mpc:.4f}, Corrected={val:.4f}")

def main():
    # Find most recent CSV files
    data_dir = os.path.expanduser('~/PERL/control_platform_v2/src/multi_robot_controller_v2/data/logs')
    
    if len(sys.argv) > 1:
        csv_files = [sys.argv[1]]
    else:
        # Find most recent files
        csv_files = sorted(glob(os.path.join(data_dir, 'robot_*.csv')), 
                          key=os.path.getmtime, reverse=True)
        
        if not csv_files:
            print(f"No CSV files found in {data_dir}")
            return
        
        # Get the most recent experiment
        latest_timestamp = os.path.basename(csv_files[0]).split('_')[-1].replace('.csv', '')
        csv_files = [f for f in csv_files if latest_timestamp in f]
        csv_files = sorted(csv_files)
    
    print(f"Found {len(csv_files)} files from latest experiment")
    
    for csv_file in csv_files:
        try:
            check_commands(csv_file)
        except Exception as e:
            print(f"Error analyzing {csv_file}: {e}")

if __name__ == "__main__":
    main()