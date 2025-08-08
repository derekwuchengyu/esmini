import ctypes
from cv2 import log
import evaluate
from sys import platform
import pandas as pd
import numpy as np
import re
import os
import math
import sys
import os.path

# # Add Two-Dimensional-Time-To-Collision package path
# two_d_ttc_path = '/home/hcis-s19/Documents/ChengYu/Two-Dimensional-Time-To-Collision'
# if os.path.exists(two_d_ttc_path):
#     sys.path.append(two_d_ttc_path)
#     try:
#         from TTC_calculation import TTC_calculation
#     except ImportError:
#         print("Warning: Could not import TTC_calculation from Two-Dimensional-Time-To-Collision package")
#         TTC_calculation = None
# else:
#     print("Warning: Two-Dimensional-Time-To-Collision package not found")
#     TTC_calculation = None

class SEScenarioObjectState(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("model_id", ctypes.c_int),
        ("control", ctypes.c_int),
        ("timestamp", ctypes.c_float),
        ("x", ctypes.c_float),
        ("y", ctypes.c_float),
        ("z", ctypes.c_float),
        ("h", ctypes.c_float),
        ("p", ctypes.c_float),
        ("r", ctypes.c_float),
        ("roadId", ctypes.c_int),
        ("junctionId", ctypes.c_int),
        ("t", ctypes.c_float),
        ("laneId", ctypes.c_int),
        ("laneOffset", ctypes.c_float),
        ("s", ctypes.c_float),
        ("speed", ctypes.c_float),
        ("centerOffsetX", ctypes.c_float),
        ("centerOffsetY", ctypes.c_float),
        ("centerOffsetZ", ctypes.c_float),
        ("width", ctypes.c_float),
        ("length", ctypes.c_float),
        ("height", ctypes.c_float),
        ("objectType", ctypes.c_int),
        ("objectCategory", ctypes.c_int),
        ("wheelAngle", ctypes.c_float),
        ("wheelRot", ctypes.c_float),
    ]


class SEParameter(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("value", ctypes.c_void_p),
    ]


def init_esmini():
    # print("Initializing esmini")
    if platform == "linux" or platform == "linux2":
        se = ctypes.CDLL("./bin/libesminiLib.so")
    elif platform == "darwin":
        se = ctypes.CDLL("./bin/libesminiLib.dylib")
    elif platform == "win32":
        se = ctypes.CDLL("./bin/esminiLib.dll")
    else:
        print("Unsupported platform: {}".format(platform))
        quit()

    # specify arguments types of esmini function
    se.SE_InitWithArgs.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.POINTER(ctypes.c_char))]
    se.SE_StepDT.argtypes = [ctypes.c_float]
    se.SE_ReportObjectSpeed.argtypes = [ctypes.c_int, ctypes.c_float]
    se.SE_GetObjectAcceleration.argtypes = [ctypes.c_int]
    se.SE_GetObjectName.restype = ctypes.POINTER(ctypes.c_char)
    se.SE_GetSimTimeStep.restype = ctypes.c_float
    se.SE_GetSimulationTime.restype = ctypes.c_float
    se.SE_GetObjectAcceleration.restype = ctypes.c_float
    se.SE_GetParameterDouble.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double)]
    se.SE_GetParameterDouble.restype = ctypes.c_int

    return se

def evaluate_run_with_args(se, index):
    return evaluate.run(se, 'ori', False, 0.05, index)


def calculate_distance(pos1, pos2):
    return np.linalg.norm(np.array(pos1) - np.array(pos2))

def calculate_ttc(ego_pos, ego_raw_vel, ego_heading, other_pos, other_raw_vel, other_heading):
    """
    Calculate TTC considering the relative position and velocity of two agents.

    Args:
        ego_pos (tuple): (x, y) position of the ego vehicle.
        ego_raw_vel (float): speed of the ego vehicle.
        ego_heading (float): Heading angle of the ego vehicle (in radians).
        other_pos (tuple): (x, y) position of the other vehicle.
        other_raw_vel (float): speed of the other vehicle.
        other_heading (float): Heading angle of the other vehicle (in radians).

    Returns:
        tuple: The TTC value and the relative distance along heading. Returns (float('inf'), None) if no collision is expected.
    """
    ego_vel = [ego_raw_vel * np.cos(ego_heading), ego_raw_vel * np.sin(ego_heading)]
    other_vel = [other_raw_vel * np.cos(other_heading), other_raw_vel * np.sin(other_heading)]
    # print("ego_heading: ", ego_heading, "ego_vel: ", ego_vel, "other_heading: ", other_heading, "other_vel: ", other_vel)

    # Relative position and velocity
    rel_pos = np.array([other_pos[0] - ego_pos[0], other_pos[1] - ego_pos[1]])
    rel_vel = np.array([other_vel[0] - ego_vel[0], other_vel[1] - ego_vel[1]])

    # Project relative position onto ego heading
    ego_direction = np.array([np.cos(ego_heading), np.sin(ego_heading)])
    rel_dist_along_heading = np.dot(rel_pos, ego_direction)
    # print("rel_dist_along_heading: ", rel_dist_along_heading)

    # Skip objects behind ego or too far away
    if rel_dist_along_heading < -5.0:  # Behind ego and more than 1 meter away
        return float('inf'), None

    # Distance magnitude
    distance = np.linalg.norm(rel_pos)

    # Relative speed along heading
    rel_speed_along_heading = np.dot(rel_vel, ego_direction)

    if rel_speed_along_heading >= 0:
        # Vehicles are moving apart or stationary relative to each other
        return float('inf'), None

    # Calculate TTC
    ttc = distance / abs(rel_speed_along_heading)
    return ttc, rel_dist_along_heading


def calculate_2d_ttc_from_states(ego_state, other_state):
    """
    Calculate 2D TTC using Two-Dimensional-Time-To-Collision package approach.
    
    Args:
        ego_state: SEScenarioObjectState for ego vehicle
        other_state: SEScenarioObjectState for other vehicle
        
    Returns:
        float: TTC value, returns float('inf') if no collision expected
    """
    if TTC_calculation is None:
        # Fallback to original method
        ego_pos = [ego_state.x, ego_state.y]
        other_pos = [other_state.x, other_state.y]
        ttc, _ = calculate_ttc(ego_pos, ego_state.speed, ego_state.h, 
                             other_pos, other_state.speed, other_state.h)
        return ttc
    
    # Prepare data for 2D TTC calculation
    ttc_data = {
        'x_i': ego_state.x,
        'y_i': ego_state.y,
        'vx_i': ego_state.speed * np.cos(ego_state.h),
        'vy_i': ego_state.speed * np.sin(ego_state.h),
        'hx_i': np.cos(ego_state.h),
        'hy_i': np.sin(ego_state.h),
        'length_i': ego_state.length,
        'width_i': ego_state.width,
        'x_j': other_state.x,
        'y_j': other_state.y,
        'vx_j': other_state.speed * np.cos(other_state.h),
        'vy_j': other_state.speed * np.sin(other_state.h),
        'hx_j': np.cos(other_state.h),
        'hy_j': np.sin(other_state.h),
        'length_j': other_state.length,
        'width_j': other_state.width
    }
    
    try:
        # Use 2D TTC calculation
        ttc_result = TTC_calculation([ttc_data])
        if len(ttc_result) > 0 and 'TTC' in ttc_result[0]:
            return ttc_result[0]['TTC']
        else:
            return float('inf')
    except Exception as e:
        print(f"Error in 2D TTC calculation: {e}")
        # Fallback to original method
        ego_pos = [ego_state.x, ego_state.y]
        other_pos = [other_state.x, other_state.y]
        ttc, _ = calculate_ttc(ego_pos, ego_state.speed, ego_state.h, 
                             other_pos, other_state.speed, other_state.h)
        return ttc


def get_parameter_value(param_name, se):
    param_value = ctypes.c_double()  # Assuming all parameters are doubles
    result = se.SE_GetParameterDouble(param_name.encode('utf-8'), ctypes.byref(param_value))
    if result == 0:  # Assuming 0 indicates success
        return param_value.value
    else:
        return None  # If retrieval fails, return None
    
def update_csv_param_range():
    import csv
    with open('param_range.csv', mode='w') as file:
        writer = csv.writer(file)
        writer.writerow(['param_name', 'min', 'max'])


def extract_pextract_parameters_from_log(log_file_path):
    parameters = {}
    with open(log_file_path, 'r') as file:
        for line in file:
            match = re.search(r'\[Parameters\.cpp::Print::\d+\].*?\b(\w+)\s*=\s*(\S+)', line)
            if match:
                key, value = match.groups()
                if not key.startswith('Agent') and not key.startswith('Ego'):
                    continue # Skip non-agent parameters
                try:
                    value = float(value)
                except ValueError:
                    pass
                parameters[key] = value
    # print(f"Extracted parameters from {log_file_path}: {parameters}")
    return parameters

def extract_parameters_from_log_2(log_file_path):
    parameters = {}
    with open(log_file_path, 'r') as file:
        lines = file.readlines()
        for line in lines:
            if 'ScenarioReader.cpp / 158 / loadOSCFile():' in line:
                parts = line.split(':')
                param_name = parts[1].strip()
                param_value = float(parts[2].strip())
                parameters[param_name] = param_value
    return parameters

def read_csv_data(file_path):
    with open(file_path, 'r') as file:
        first_line = file.readline().strip()
        if first_line.startswith("Version:"):
            data = pd.read_csv(file_path, skiprows=1)
        else:
            data = pd.read_csv(file_path)
    data.columns = data.columns.str.strip()  # Remove whitespace from column names
    data = data.applymap(lambda x: x.strip() if isinstance(x, str) else x)  # Remove whitespace from values
    return data

def get_parameters_from_log_csv(log_file_name, log_folder):
    scenario_name = "_".join(log_file_name.split('_')[:-3])
    log_csv_path = f'{log_folder}/{scenario_name}_permutation_value.csv'
    # print(log_file_name,scenario_name, log_csv_path);exit()
    data = pd.read_csv(log_csv_path)
    data = data[data.permutation == log_file_name]
    if data.empty:
        return None
    parameters = data.iloc[0, 1:].to_dict()
    return parameters


"""
Functions for using Two-Dimensional-Time-To-Collision
https://github.com/Yiru-Jiao/Two-Dimensional-Time-To-Collision/tree/main

Example usage:
    # For real-time simulation
    ttc = calculate_2d_ttc_from_states(ego_state, other_state)
    
    # For CSV data analysis
    csv_data = read_csv_data('simulation_data.csv')
    ttc_results = calculate_ttc_from_csv_data(csv_data, ('Ego', 'Agent1'), use_2d_ttc=True)
    min_ttc = min(ttc_results) if ttc_results else float('inf')
    
    # For extracting data for external TTC calculation
    if TTC_calculation is not None:
        ttc_data_df = extract_ttc_data(csv_data, ('Ego', 'Agent1'))
        ttc_data_list = ttc_data_df.to_dict('records')
        ttc_calculation_results = TTC_calculation(ttc_data_list)
"""

def load_and_parse_csv(file_path):
    """
    Load and parse the esmini CSV data file.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame with parsed data
    """
    # Read the CSV file, skipping the header information
    with open(file_path, 'r') as f:
        lines = f.readlines()
    
    # Find the line with column headers (starts with "Index")
    header_line_idx = None
    for i, line in enumerate(lines):
        if line.startswith('Index'):
            header_line_idx = i
            break
    
    if header_line_idx is None:
        raise ValueError("Could not find header line in CSV file")
    
    # Read the data starting from the header line
    df = pd.read_csv(file_path, skiprows=header_line_idx)
    
    # Clean column names (remove extra spaces and characters)
    df.columns = df.columns.str.strip()
    
    return df


def extract_ttc_data(df, entity_names=('Ego','Agent1')):
    """
    Extract and transform the data into the format required for 2D TTC calculation.
    
    Args:
        df: DataFrame with esmini simulation data
        entity_names: Tuple of entity names to extract data for
        
    Returns:
        DataFrame with TTC input format compatible with Two-Dimensional-Time-To-Collision package
    """
    ttc_data = []
    
    # Find entity IDs from the first row
    row = df.head(1).iloc[0]
    e1_id = e2_id = None

    for col in df.columns:
        if pd.notna(row[col]) and entity_names[0] in str(row[col]):
            e1_id = col.split(' ')[0]
        elif pd.notna(row[col]) and entity_names[1] in str(row[col]):
            e2_id = col.split(' ')[0]

    if e1_id is None or e2_id is None:
        print(f"Warning: Could not find entity IDs for {entity_names}")
        return pd.DataFrame()
    
    for idx, row in df.iterrows():
        # Skip rows with missing data
        if pd.isna(row).any():
            continue
            
        try:
            # Extract Ego vehicle data (vehicle #1)
            entity1_data = {
                'timestamp': row['TimeStamp [s]'],
                'x_i': row[f'{e1_id} World_Position_X [m]'],
                'y_i': row[f'{e1_id} World_Position_Y [m]'],
                'vx_i': row[f'{e1_id} Vel_X [m/s]'],
                'vy_i': row[f'{e1_id} Vel_Y [m/s]'],
                'length_i': row[f'{e1_id} bb_length [m]'],
                'width_i': row[f'{e1_id} bb_width [m]'],
                'heading_i': row[f'{e1_id} World_Heading_Angle [rad]']
            }
            
            # Extract Agent vehicle data (vehicle #2)
            entity2_data = {
                'x_j': row[f'{e2_id} World_Position_X [m]'],
                'y_j': row[f'{e2_id} World_Position_Y [m]'],
                'vx_j': row[f'{e2_id} Vel_X [m/s]'],
                'vy_j': row[f'{e2_id} Vel_Y [m/s]'],
                'length_j': row[f'{e2_id} bb_length [m]'],
                'width_j': row[f'{e2_id} bb_width [m]'],
                'heading_j': row[f'{e2_id} World_Heading_Angle [rad]']
            }
            
            # Calculate heading direction unit vectors
            entity1_hx_i = math.cos(entity1_data['heading_i'])
            entity1_hy_i = math.sin(entity1_data['heading_i'])
            entity2_hx_j = math.cos(entity2_data['heading_j'])
            entity2_hy_j = math.sin(entity2_data['heading_j'])

            # Combine all data for TTC calculation
            ttc_row = {
                'timestamp': entity1_data['timestamp'],
                'x_i': entity1_data['x_i'],
                'y_i': entity1_data['y_i'],
                'vx_i': entity1_data['vx_i'],
                'vy_i': entity1_data['vy_i'],
                'hx_i': entity1_hx_i,
                'hy_i': entity1_hy_i,
                'length_i': entity1_data['length_i'],
                'width_i': entity1_data['width_i'],
                'x_j': entity2_data['x_j'],
                'y_j': entity2_data['y_j'],
                'vx_j': entity2_data['vx_j'],
                'vy_j': entity2_data['vy_j'],
                'hx_j': entity2_hx_j,
                'hy_j': entity2_hy_j,
                'length_j': entity2_data['length_j'],
                'width_j': entity2_data['width_j']
            }
            
            ttc_data.append(ttc_row)
            
        except KeyError as e:
            print(f"Warning: Missing column {e} in row {idx}")
            continue
    
    return pd.DataFrame(ttc_data)


def calculate_ttc_from_csv_data(csv_data, entity_names=('Ego', 'Agent1'), use_2d_ttc=True):
    """
    Calculate TTC from CSV data using either 2D TTC or traditional method.
    
    Args:
        csv_data: DataFrame with simulation data
        entity_names: Tuple of entity names
        use_2d_ttc: Whether to use 2D TTC calculation
        
    Returns:
        list: List of TTC values for each timestamp
    """
    ttc_results = []
    
    if use_2d_ttc and TTC_calculation is not None:
        # Use 2D TTC calculation
        try:
            # First, try to load as esmini CSV format
            ttc_data_df = extract_ttc_data(csv_data, entity_names)
            if not ttc_data_df.empty:
                ttc_data_list = ttc_data_df.to_dict('records')
                ttc_calculation_results = TTC_calculation(ttc_data_list)
                ttc_results = [result.get('TTC', float('inf')) if isinstance(result, dict) else float('inf') 
                              for result in ttc_calculation_results]
            else:
                print("Warning: Could not extract TTC data, falling back to traditional method")
                use_2d_ttc = False
        except Exception as e:
            print(f"Error in 2D TTC calculation: {e}")
            use_2d_ttc = False
    
    if not use_2d_ttc:
        # Fallback to traditional method
        ttc_results = []
        entities_data = {}
        
        for _, row in csv_data.iterrows():
            if 'name' in row:
                entity_name = row['name']
                if entity_name in entity_names:
                    entities_data[entity_name] = {
                        'pos': [float(row['x']), float(row['y'])],
                        'speed': float(row['speed']),
                        'heading': float(row['h'])
                    }
                
                # Calculate TTC when we have data for both entities
                if len(entities_data) == len(entity_names):
                    ego_data = entities_data[entity_names[0]]
                    other_data = entities_data[entity_names[1]]
                    ttc, _ = calculate_ttc(
                        ego_data['pos'], ego_data['speed'], ego_data['heading'],
                        other_data['pos'], other_data['speed'], other_data['heading']
                    )
                    ttc_results.append(ttc)
    
def test_ttc_calculation():
    """
    Simple test function to verify TTC calculation methods.
    """
    print("Testing TTC calculation methods...")
    
    # Create mock object states for testing
    class MockState:
        def __init__(self, x, y, speed, h, length=4.5, width=2.0):
            self.x = x
            self.y = y
            self.speed = speed
            self.h = h  # heading in radians
            self.length = length
            self.width = width
    
    # Test scenario: two vehicles approaching each other
    ego_state = MockState(x=0.0, y=0.0, speed=10.0, h=0.0)  # Moving east
    other_state = MockState(x=20.0, y=0.0, speed=15.0, h=math.pi)  # Moving west
    
    # Test traditional TTC calculation
    ego_pos = [ego_state.x, ego_state.y]
    other_pos = [other_state.x, other_state.y]
    traditional_ttc, _ = calculate_ttc(ego_pos, ego_state.speed, ego_state.h, 
                                     other_pos, other_state.speed, other_state.h)
    
    # Test 2D TTC calculation
    if TTC_calculation is not None:
        ttc_2d = calculate_2d_ttc_from_states(ego_state, other_state)
        print(f"Traditional TTC: {traditional_ttc:.3f} seconds")
        print(f"2D TTC: {ttc_2d:.3f} seconds")
    else:
        print(f"Traditional TTC: {traditional_ttc:.3f} seconds")
        print("2D TTC package not available")
    
    # Test with CSV-like data
    test_data = pd.DataFrame([
        {'name': 'Ego', 'time': 0.0, 'x': 0.0, 'y': 0.0, 'speed': 10.0, 'h': 0.0},
        {'name': 'Agent1', 'time': 0.0, 'x': 20.0, 'y': 0.0, 'speed': 15.0, 'h': math.pi},
    ])
    
    ttc_results = calculate_ttc_from_csv_data(test_data, ('Ego', 'Agent1'), use_2d_ttc=False)
    if ttc_results:
        print(f"CSV-based TTC (traditional): {min(ttc_results):.3f} seconds")
    
    print("TTC calculation test completed.")


if __name__ == "__main__":
    test_ttc_calculation()