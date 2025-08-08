# Launch parallel esmini runs as defined by a parameter value distribution

#
# Example:
# python ./scripts/run_distribution.py --osc .\resources\xosc\cut-in.xosc --param_dist .\resources\xosc\cut-in_parameter_set.xosc --fixed_timestep 0.05 --headless

"""
print('Time {:.2f} ObjId {} roadId {} laneId {} s {:.2f} laneOffset {:.2f} s {:.2f} x {:.2f} y {:.2f} heading {:.2f}'.format(
    ego_state.timestamp, ego_state.id, ego_state.roadId, ego_state.laneId, ego_state.s, ego_state.laneOffset,
    ego_state.s, ego_state.x, ego_state.y, ego_state.h))
"""


from multiprocessing.pool import ThreadPool
import subprocess
import sys
import os.path
from ttc_util import *
from ttc_config import *
import csv
import ctypes
import pandas as pd
import os
import argparse
from tqdm import tqdm


if len(sys.argv) < 3 and 0:
    print('Usage: {} <esmini args>'.format(os.path.basename(sys.argv[0])))
    print('\nMake sure to add at least:')
    print('  --osc <scenario file>')
    print('  --param_dist <parameter distribution file>')
    print('  --fixed_timestep <timestep>')
    print('  --headless')
    print('\nExample:\n  python {} --osc cut-in.xosc --param_dist param_set.xosc --fixed_timestep 0.05 --headless'.
        format(os.path.basename(sys.argv[0])))
    exit(-1)


TTC_THRESHOLD = 2.5

# globals
launched = 0
done = 0
n_runs = 0


def calculate_ttc_fast(ego_pos, ego_vel, ego_heading, other_pos, other_vel, other_heading, 
                      ego_length=5.04, ego_width=2.0, other_length=5.04, other_width=2.0):
    """
    Fast TTC calculation optimized for speed.
    
    Args:
        ego_pos (tuple): (x, y) position of the ego vehicle.
        ego_vel (tuple): (vx, vy) velocity components of the ego vehicle.
        ego_heading (float): Heading angle of the ego vehicle (in radians).
        other_pos (tuple): (x, y) position of the other vehicle.
        other_vel (tuple): (vx, vy) velocity components of the other vehicle.
        other_heading (float): Heading angle of the other vehicle (in radians).
        ego_length (float): Length of ego vehicle for collision detection.
        ego_width (float): Width of ego vehicle for collision detection.
        other_length (float): Length of other vehicle for collision detection.
        other_width (float): Width of other vehicle for collision detection.

    Returns:
        float: The TTC value. Returns float('inf') if no collision is expected.
    """
    # Calculate relative position (vectorized)
    dx = other_pos[0] - ego_pos[0]
    dy = other_pos[1] - ego_pos[1]
    
    # Fast distance calculation
    distance_sq = dx * dx + dy * dy
    distance = math.sqrt(distance_sq)
    
    # Quick rejection for very distant vehicles (avoid expensive calculations)
    if distance > 100.0:  # 100m threshold
        return float('inf')
    
    # Calculate relative velocity
    dvx = other_vel[0] - ego_vel[0]
    dvy = other_vel[1] - ego_vel[1]
    
    # Fast relative speed check
    rel_speed_sq = dvx * dvx + dvy * dvy
    
    if rel_speed_sq < 1e-12:  # Essentially stationary
        return float('inf')
    
    # Calculate closing speed (dot product optimization)
    closing_speed = -(dx * dvx + dy * dvy) / distance
    
    if closing_speed <= 0:
        return float('inf')  # Moving apart
    
    # Quick heading-based filtering
    cos_ego = math.cos(ego_heading)
    sin_ego = math.sin(ego_heading)
    
    # Project relative position onto ego heading
    rel_dist_along_heading = dx * cos_ego + dy * sin_ego
    
    # Quick rejection for vehicles too far behind
    if rel_dist_along_heading < -10.0:
        return float('inf')
    
    # Lateral distance check (perpendicular to ego heading)
    lateral_distance = abs(-dx * sin_ego + dy * cos_ego)
    if lateral_distance > 20.0:
        return float('inf')
    
    # Calculate minimum safe distance (simplified)
    min_safe_distance = math.sqrt(((ego_length + other_length) * 0.5)**2 + 
                                  ((ego_width + other_width) * 0.5)**2)
    
    # Final TTC calculation
    if distance <= min_safe_distance:
        return 0.0
    
    ttc = (distance - min_safe_distance) / closing_speed
    return max(0.0, ttc)

def is_ttc_change_reasonable(current_ttc, prev_ttc, threshold=3.0):
    """
    Check if TTC change between consecutive timesteps is reasonable.
    
    Args:
        current_ttc (float): Current TTC value
        prev_ttc (float): Previous TTC value
        threshold (float): Maximum allowed ratio change
        
    Returns:
        bool: True if change is reasonable, False if it's an outlier
    """
    # Skip check for infinite values
    if current_ttc == float('inf') or prev_ttc == float('inf'):
        return False
    
    # Skip check for very small values (near-collision scenarios)
    if current_ttc < 10 or prev_ttc < 10:
        return True
    
    # Calculate the ratio of change
    ratio = max(current_ttc, prev_ttc) / min(current_ttc, prev_ttc)
    
    # Return True if change is within threshold
    return ratio <= threshold

def calculate_ttc_for_scenario_fast(scenario_name, dat_folder, log_folder, metrics_folder):
    """
    Fast TTC calculation for all CSV files in the scenario.
    Optimized for speed with vectorized operations and efficient data handling.
    """
    logger_csv = [file_name for file_name in os.listdir(dat_folder) 
                  if file_name.endswith('.csv') and file_name.startswith(scenario_name+'_')]

    logger_csv.sort(key=lambda x:int(x.split('_')[-3]))
    # print(f"Found {logger_csv}")

    if not logger_csv:
        print(f"No CSV files found for scenario: {scenario_name}")
        return
    
    # Create output directory if it doesn't exist
    # os.makedirs('ttc_result', exist_ok=True)
    
    # Create metrics CSV
    metrics_csv = os.path.join(metrics_folder, f'{scenario_name}_metrics.csv')
    
    #read parameter_csv
    parameter_csv = os.path.join(log_folder, f'{scenario_name}_permutation_value.csv')
    param_data = pd.read_csv(parameter_csv)
    
    # Simple header for now
    header = ['file_name', 'min_ttc', 'min_ttc_timestamp', 'min_ego_a1_ttc', 'min_ego_a1_ttc_timestamp', 'min_ego_a2_ttc', 'min_ego_a2_ttc_timestamp', 'min_a1_a2_ttc', 'min_a1_a2_ttc_timestamp']

    header += [param for param in UPDATE_PARAMS]

    with open(metrics_csv, mode='w', newline='') as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(header)

    for file_name in tqdm(logger_csv, desc="Calculating TTC"):
        csv_path = os.path.join(dat_folder, file_name)
        # print(f"Processing file: {csv_path}")
        # get parameter data
        filtered_data = param_data[param_data['permutation'] == file_name.replace('.csv', '.txt')]
        

        try:
            # First, check what columns are available in the CSV
            temp_df = pd.read_csv(csv_path, skiprows=6, nrows=1)
            available_cols = [col.strip() for col in temp_df.columns]
            
            # Check if agent #3 exists
            has_agent3 = any('#3 World_Position_X [m]' in col for col in available_cols)
            
            # Define required columns based on available agents
            required_cols = [
                ' TimeStamp [s] ',
                ' #1 World_Position_X [m] ', ' #1 World_Position_Y [m] ',
                ' #1 Vel_X [m/s] ', ' #1 Vel_Y [m/s] ', ' #1 World_Heading_Angle [rad] ',
                ' #1 bb_length [m] ', ' #1 bb_width [m] ',
                ' #2 World_Position_X [m] ', ' #2 World_Position_Y [m] ',
                ' #2 Vel_X [m/s] ', ' #2 Vel_Y [m/s] ', ' #2 World_Heading_Angle [rad] ',
                ' #2 bb_length [m] ', ' #2 bb_width [m] ', ' #2 Current_Speed [m/s] '
            ]
            
            # Add agent #3 columns only if they exist
            if has_agent3:
                required_cols.extend([
                    ' #3 World_Position_X [m] ', ' #3 World_Position_Y [m] ',
                    ' #3 Vel_X [m/s] ', ' #3 Vel_Y [m/s] ', ' #3 World_Heading_Angle [rad] ',
                    ' #3 bb_length [m] ', ' #3 bb_width [m] ', ' #3 Current_Speed [m/s] '
                ])
                
            required_cols.append(' #1 Current_Speed [m/s] ')  # Add agent #2 current speed
            
            # Read CSV with optimized settings
            df = pd.read_csv(csv_path, skiprows=6, usecols=required_cols, 
                           dtype=np.float64, engine='c')
            df.columns = df.columns.str.strip()  # Remove leading/trailing whitespace from column names
            
            # Filter by time threshold once
            df = df[df['TimeStamp [s]'] >= 2]
            
            if df.empty:
                continue
            
            # Extract all data as numpy arrays for vectorized operations
            timestamps = df['TimeStamp [s]'].values
            
            # Ego vehicle data
            ego_x = df['#1 World_Position_X [m]'].values
            ego_y = df['#1 World_Position_Y [m]'].values
            ego_vx = df['#1 Vel_X [m/s]'].values
            ego_vy = df['#1 Vel_Y [m/s]'].values
            ego_heading = df['#1 World_Heading_Angle [rad]'].values
            ego_length = df['#1 bb_length [m]'].values[0]  # Constant
            ego_width = df['#1 bb_width [m]'].values[0]    # Constant
            ego_current_speed = df['#1 Current_Speed [m/s]'].values
            
            # Agent1 data
            a1_x = df['#2 World_Position_X [m]'].values
            a1_y = df['#2 World_Position_Y [m]'].values
            a1_vx = df['#2 Vel_X [m/s]'].values
            a1_vy = df['#2 Vel_Y [m/s]'].values
            a1_heading = df['#2 World_Heading_Angle [rad]'].values
            a1_length = df['#2 bb_length [m]'].values[0]   # Constant
            a1_width = df['#2 bb_width [m]'].values[0]     # Constant
            a1_current_speed = df['#2 Current_Speed [m/s]'].values
            
            # Agent2 data (only if agent #3 exists)
            if has_agent3:
                a2_x = df['#3 World_Position_X [m]'].values
                a2_y = df['#3 World_Position_Y [m]'].values
                a2_vx = df['#3 Vel_X [m/s]'].values
                a2_vy = df['#3 Vel_Y [m/s]'].values
                a2_heading = df['#3 World_Heading_Angle [rad]'].values
                a2_length = df['#3 bb_length [m]'].values[0]   # Constant
                a2_width = df['#3 bb_width [m]'].values[0]     # Constant
                a2_current_speed = df['#3 Current_Speed [m/s]'].values

            # Initialize minimum TTC values
            min_ttc = float('inf')
            min_ego_a1_ttc = float('inf')
            min_ego_a2_ttc = float('inf')
            min_a1_a2_ttc = float('inf')
            
            # Initialize timestamp tracking for minimum TTC
            min_ttc_timestamp = 0.0
            min_ego_a1_ttc_timestamp = 0.0
            min_ego_a2_ttc_timestamp = 0.0
            min_a1_a2_ttc_timestamp = 0.0
            
            # Initialize previous TTC values for outlier detection
            prev_ttc_ea1 = float('inf')
            prev_ttc_ea2 = float('inf')
            prev_ttc_a1a2 = float('inf')
            
            # TTC change threshold (maximum allowed ratio change)
            ttc_change_threshold = 3.0  # Allow up to 3x change between consecutive timesteps
            
            # Vectorized TTC calculations
            n_points = len(timestamps)
            
            for i in range(n_points):
                current_timestamp = timestamps[i]
                
                # Initialize TTC values for this iteration
                ttc_ea2 = float('inf')
                ttc_a1a2 = float('inf')
                
                
                # Only calculate TTC if agent #2 current speed > 1 (trigger 後開始計算)
                if a1_current_speed[i] < 1:
                    continue
                
                # Ego-Agent1 TTC
                ttc_ea1 = calculate_ttc_fast(
                    (ego_x[i], ego_y[i]), (ego_vx[i], ego_vy[i]), ego_heading[i],
                    (a1_x[i], a1_y[i]), (a1_vx[i], a1_vy[i]), a1_heading[i],
                    ego_length, ego_width, a1_length, a1_width
                )
                
                # Check if TTC change is reasonable (防呆機制)
                if is_ttc_change_reasonable(ttc_ea1, prev_ttc_ea1, ttc_change_threshold):
                    if ttc_ea1 < min_ego_a1_ttc:
                        min_ego_a1_ttc = ttc_ea1
                        min_ego_a1_ttc_timestamp = current_timestamp
                prev_ttc_ea1 = ttc_ea1

                
                # Ego-Agent2 TTC (only if agent #3 exists)
                if has_agent3:
                    ttc_ea2 = calculate_ttc_fast(
                        (ego_x[i], ego_y[i]), (ego_vx[i], ego_vy[i]), ego_heading[i],
                        (a2_x[i], a2_y[i]), (a2_vx[i], a2_vy[i]), a2_heading[i],
                        ego_length, ego_width, a2_length, a2_width
                    )
                    
                    # Check if TTC change is reasonable (防呆機制)
                    if is_ttc_change_reasonable(ttc_ea2, prev_ttc_ea2, ttc_change_threshold):
                        if ttc_ea2 < min_ego_a2_ttc:
                            min_ego_a2_ttc = ttc_ea2
                            min_ego_a2_ttc_timestamp = current_timestamp
                    prev_ttc_ea2 = ttc_ea2
                    
                    # Agent1-Agent2 TTC (only if agent #3 exists)
                    ttc_a1a2 = calculate_ttc_fast(
                        (a1_x[i], a1_y[i]), (a1_vx[i], a1_vy[i]), a1_heading[i],
                        (a2_x[i], a2_y[i]), (a2_vx[i], a2_vy[i]), a2_heading[i],
                        a1_length, a1_width, a2_length, a2_width
                    )
                    
                    # Check if TTC change is reasonable (防呆機制)
                    if is_ttc_change_reasonable(ttc_a1a2, prev_ttc_a1a2, ttc_change_threshold):
                        if ttc_a1a2 < min_a1_a2_ttc:
                            min_a1_a2_ttc = ttc_a1a2
                            min_a1_a2_ttc_timestamp = current_timestamp
                        prev_ttc_a1a2 = ttc_a1a2

                # print(f"timestamp: {current_timestamp}, ego_speed: {ego_current_speed[i]}, a1_current_speed: {a1_current_speed[i]}, ttc_ea1: {ttc_ea1}   a2_speed: {a2_current_speed[i]}, ttc_ea2: {ttc_ea2}, ttc_a1a2: {ttc_a1a2}")


            # Overall minimum TTC and its timestamp
            if has_agent3:
                min_ttc = min(min_ego_a1_ttc, min_ego_a2_ttc)
                # Determine which pair had the minimum TTC and get its timestamp
                if min_ttc == min_ego_a1_ttc:
                    min_ttc_timestamp = min_ego_a1_ttc_timestamp
                elif min_ttc == min_ego_a2_ttc:
                    min_ttc_timestamp = min_ego_a2_ttc_timestamp
            else:
                # Only ego and agent1 exist
                min_ttc = min_ego_a1_ttc
                min_ttc_timestamp = min_ego_a1_ttc_timestamp

            # Get parameter values from filtered_data
            param_values = []
            for param in UPDATE_PARAMS:
                if not filtered_data.empty and param in filtered_data.columns:
                    # Get the first (and usually only) value for this parameter
                    param_value = filtered_data[param].iloc[0]
                    if has_agent3:
                        param_values.append(param_value)
                    else:
                        # For parameters related to Agent2, use N/A if no agent3
                        if 'Agent2' in param:
                            param_values.append("N/A")
                        else:
                            param_values.append(param_value)
                else:
                    # If parameter not found in filtered_data, use N/A
                    param_values.append("N/A")

            # Write results to CSV
            with open(metrics_csv, mode='a', newline='') as file:
                csv_writer = csv.writer(file)
                base_row = [
                    file_name,
                    f"{min_ttc:.3f}",
                    f"{min_ttc_timestamp:.3f}",
                    f"{min_ego_a1_ttc:.3f}",
                    f"{min_ego_a1_ttc_timestamp:.3f}"
                ]
                
                if has_agent3:
                    base_row.extend([
                        f"{min_ego_a2_ttc:.3f}",
                        f"{min_ego_a2_ttc_timestamp:.3f}",
                        f"{min_a1_a2_ttc:.3f}",
                        f"{min_a1_a2_ttc_timestamp:.3f}"
                    ])
                else:
                    # No agent #3, use N/A for agent2-related values
                    base_row.extend([
                        "N/A",  # min_ego_a2_ttc
                        "N/A",  # min_ego_a2_ttc_timestamp
                        "N/A",  # min_a1_a2_ttc
                        "N/A"   # min_a1_a2_ttc_timestamp
                    ])
                
                # Add parameter values
                base_row.extend(param_values)
                csv_writer.writerow(base_row)

        except Exception as e:
            print(f"Error processing {file_name}: {e}")
            continue

    print(f"TTC calculation completed for scenario: {scenario_name}")

def update_csv_param_range_all(scenario_name, metrics_folder, config_folder):
    metrics_file = f"{scenario_name}_metrics.csv"
    metrics_csv = os.path.join(metrics_folder, metrics_file)
        
    if 1:
        data = pd.read_csv(metrics_csv)
    # else:
        # print(f"File not found: {metrics_csv}")
        # return
    
    # 計算最大最小值
    filtered_data = data[data['min_ttc'] < TTC_THRESHOLD]
    if filtered_data.empty:
        filtered_data = data[data['min_ttc'] == data['min_ttc'].min()].iloc[0:1]
        # # 把file name 記錄下來
        with open("none_critical_scenario_combined_0806.txt", "a") as f:
            f.write(os.path.basename(metrics_csv) + "\n")
    
    
    # Filter UPDATE_PARAMS to only include columns that exist in filtered_data
    valid_update_params = [param for param in UPDATE_PARAMS if param in filtered_data.columns]
    
    stats = filtered_data[valid_update_params].agg(['max', 'min'])
    # print("Filtered data:")
    # print(filtered_data)
    # print("\nStats dataframe with parameters:")
    # print(stats)
    # exit()

    # 解析文件路徑
    scenario_folder = '_'.join(os.path.basename(metrics_csv).split('_')[:-2])
    scenario_id_csv = os.path.basename(metrics_csv).split('_')[-2] + ".csv"
    parameter_csv = os.path.join(config_folder, scenario_folder, scenario_id_csv)
    # print(scenario_folder, scenario_id_csv, parameter_csv)
        
    # 讀取數據
    original_data = pd.read_csv(parameter_csv)

    # 參數範圍篩選、調整
    changed = False
    changed_params = {}
    for param in valid_update_params:
        max_value = stats.loc['max', param]
        min_value = stats.loc['min', param]
        if pd.isna(max_value) or pd.isna(min_value):
            # print(f"Skipping parameter {param} due to NaN values in stats.")
            continue
        old_max_value = float(original_data[param].values[0].split('~')[1])
        old_min_value = float(original_data[param].values[0].split('~')[0])
        # print(f"Parameter: {param}")
        # print(f"New: {min_value}~{max_value}")
        # print(f"Old: {old_min_value}~{old_max_value}")
        if old_max_value != max_value or old_min_value != min_value:
            changed = True
            changed_params[param] = (old_min_value, old_max_value, min_value, max_value)
        original_data[param] = f"{min_value}~{max_value}"

    # 保存文件  
    original_data.to_csv(parameter_csv, index=False)
    # print(f"Updated {parameter_csv}")

    if changed:
        print("Changed!", changed_params)
        # with open("changed_scenario_combined_0115.txt", "a") as f:
        #     f.write(scenario_name + "\n")

def delete_scenario_csv_files(scenario_name, metrics_folder, dat_folder):
    # if scenario metric are calculated, and exist in ttc_result, delete the csv files
    metrics_csv = os.path.join(metrics_folder, metrifcs_csv.format(scenario_name=scenario_name))
    if not os.path.exists(metrics_csv):
        return
    csv_files = [file_name for file_name in os.listdir(dat_folder) if file_name.startswith(scenario_name) and file_name.endswith('.csv')]
    for csv_file in csv_files:
        os.remove(os.path.join(dat_folder, csv_file))
        # print(f"Deleted {csv_file}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Calculate TTC and update parameter ranges for scenarios')
    parser.add_argument('--scenario', help='Scenario name to process')
    parser.add_argument('--dat_folder', required=True, help='Folder containing .dat files')
    parser.add_argument('--log_folder', required=True, help='Folder containing log files')
    parser.add_argument('--metrics_folder', required=True, help='Folder to save metrics CSV files')
    parser.add_argument('--config_folder', required=True, help='Folder containing scenario configuration files')
    args = parser.parse_args()

    # if metrics file already exist, skip
    metrics_csv = f'ttc_result_speed30/{args.scenario}_metrics.csv'
    # metrics_csv = os.path.join(args.metrics_folder, metrifcs_csv.format(scenario_name=args.scenario))
    if 1 and os.path.exists(metrics_csv):
        print(f"Metrics file already exists.")
        exit(0)

    calculate_ttc_for_scenario_fast(args.scenario, args.dat_folder, args.log_folder, args.metrics_folder)
    update_csv_param_range_all(args.scenario, args.metrics_folder, args.config_folder)
    # delete_scenario_csv_files(args.scenario, args.metrics_folder, args.dat_folder)
