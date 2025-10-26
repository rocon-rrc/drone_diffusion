import os
import pickle
import numpy as np

def quaternion_to_euler(x, y, z, w):
    """
    Convert a quaternion into euler angles (roll, pitch, yaw) in radians.
    """
    t0 = +2.0 * (w * x + y * z)
    t1 = +1.0 - 2.0 * (x * x + y * y)
    roll_x = np.arctan2(t0, t1)

    t2 = +2.0 * (w * y - z * x)
    t2 = np.clip(t2, -1.0, 1.0)
    pitch_y = np.arcsin(t2)

    t3 = +2.0 * (w * z + x * y)
    t4 = +1.0 - 2.0 * (y * y + z * z)
    yaw_z = np.arctan2(t3, t4)

    return roll_x, pitch_y, yaw_z

def get_file_names(directory):
    file_names = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith('.csv'):
                file_names.append(os.path.join(root, file))
    return file_names

def read_csv_file(M, file_name):
    """
        M: nominal mass of the quadrotor
        file_name: path to the csv file
    """
    # The Inertia Matrix of your drone (in kg*m^2).
    Inertia_Matrix = np.array([
        [0.029125, 0, 0],    # Ixx, Ixy, Ixz
        [0, 0.029125, 0],    # Iyx, Iyy, Iyz
        [0, 0, 0.055225]     # Izx, Izy, Izz
    ])

    try:
        data = np.genfromtxt(file_name, delimiter=',', skip_header=1, dtype=float)
    except Exception as e:
        print(f"Error reading {file_name}: {e}")
        return None, None, None

    try:
        # --- Time and State Extraction ---
        t = data[:, 1]
        t = t - t[0]

        x_curr, y_curr, z_curr = data[:, 2], data[:, 3], data[:, 4]
        x_dot_curr, y_dot_curr, z_dot_curr = data[:, 5], data[:, 6], data[:, 7]
        x_ddot_curr, y_ddot_curr, z_ddot_curr = data[:, 8], data[:, 9], data[:, 10]

        q_x, q_y, q_z, q_w = data[:, 17], data[:, 18], data[:, 19], data[:, 20]
        roll_curr, pitch_curr, yaw_curr = quaternion_to_euler(q_x, q_y, q_z, q_w)
        
        # --- Commanded Torque Calculation (NEW METHOD) ---
        print(f"INFO: Calculating commanded torques for {file_name} via feedforward control...")

        # 1. Get desired orientation trajectory from quaternions
        des_q_x, des_q_y, des_q_z, des_q_w = data[:, 21], data[:, 22], data[:, 23], data[:, 24]
        des_roll, des_pitch, des_yaw = quaternion_to_euler(des_q_x, des_q_y, des_q_z, des_q_w)

        # 2. CRITICAL: Unwrap angles to handle 360-degree jumps before differentiating
        des_roll_unwrapped = np.unwrap(des_roll)
        des_pitch_unwrapped = np.unwrap(des_pitch)
        des_yaw_unwrapped = np.unwrap(des_yaw)
        
        # Stack into a single array for easier processing
        desired_euler_unwrapped = np.vstack([des_roll_unwrapped, des_pitch_unwrapped, des_yaw_unwrapped]).T

        # 3. Differentiate angles wrt time to get desired angular velocity (omega_des)
        # np.gradient is more robust than np.diff for this
        desired_omega = np.gradient(desired_euler_unwrapped, t, axis=0)

        # 4. Differentiate velocity wrt time to get desired angular acceleration (omega_dot_des)
        desired_omega_dot = np.gradient(desired_omega, t, axis=0)

        # 5. Get CURRENT angular velocity for the gyroscopic term
        omega_curr = data[:, 11:14] # curangvelx, y, z

        # 6. Apply Euler's equation as a feedforward controller
        # tau_cmd = I * desired_omega_dot + omega_curr x (I * omega_curr)
        I_omega_curr = (Inertia_Matrix @ omega_curr.T).T
        I_desired_omega_dot = (Inertia_Matrix @ desired_omega_dot.T).T
        
        cross_product_term = np.cross(omega_curr, I_omega_curr)
        
        tau_calculated = I_desired_omega_dot + cross_product_term
        
        tau_x = tau_calculated[:, 0]
        tau_y = tau_calculated[:, 1]
        tau_z = tau_calculated[:, 2]

        # Shifted torques for state representation
        tau_x_prev, tau_y_prev, tau_z_prev = np.roll(tau_x, 1), np.roll(tau_y, 1), np.roll(tau_z, 1)
        tau_x_prev[0], tau_y_prev[0], tau_z_prev[0] = 0, 0, 0

    except IndexError as e:
        raise IndexError(f"Your CSV file seems to have fewer columns than expected: {e}")
    except ValueError as e:
        raise ValueError(f"Data cannot be converted to float. Check for non-numeric values: {e}")

    terminal = np.zeros(len(t), dtype='bool')
    terminal[-1]=1
    
    states = np.array([x_curr, y_curr, z_curr,
                        x_dot_curr, y_dot_curr, z_dot_curr,
                        x_ddot_curr, y_ddot_curr, z_ddot_curr,
                        roll_curr, pitch_curr, yaw_curr,
                        tau_x_prev, tau_y_prev, tau_z_prev,])

    p_ddot = np.array([x_ddot_curr, y_ddot_curr, z_ddot_curr])
    tau = np.array([tau_x, tau_y, tau_z])
    
    # The 'actions' (residual H) will now be meaningful, as `tau` is our estimated input
    actions = tau - M * np.identity(tau.shape[0]) @ p_ddot

    return states, actions, terminal

def prepare_data():
    dataset_dir = 'dataset' # Change back to your main dataset directory if needed
    file_names = get_file_names(dataset_dir)
    if not file_names:
        print(f"Error: No .csv files found in the '{dataset_dir}' directory.")
        return
        
    data = {'states': [], 'actions': [], 'terminal': []}
    max_length = 0
    # The nominal mass M used in the calculation. Change if your drone's mass is different.
    nominal_mass = 1.0 

    for file_name in file_names:
        print(f"Processing {file_name}...")
        states, actions, terminals = read_csv_file(nominal_mass, file_name)
        if states is None:
            continue
        data['states'].append(states.T)
        data['actions'].append(actions.T)
        data['terminal'].append(terminals)
        max_length = max(max_length, states.shape[-1])

    if not data['states']:
        print("Error: No data was successfully processed. Halting.")
        return

    for key in data.keys():
        data[key] = np.concatenate(data[key], axis=0)
    
    output_path = os.path.join(dataset_dir, 'data.pkl')
    with open(output_path, 'wb') as f:
        pickle.dump(data, f)
    
    print("\n--------------------------------------------------")
    print(f"Data preparation complete.")
    print(f"Saved processed data to {output_path}")
    print(f"Please set `max_path_length` to {max_length} in your config file.")
    print("--------------------------------------------------")

if __name__ == "__main__":
    prepare_data()