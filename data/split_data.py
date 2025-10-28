import os
import pandas as pd

# --- SETTINGS YOU NEED TO CHANGE ---
# 1. The name of your single, large CSV file.
input_file_name = "drone_log.csv" 

# 2. How many lines each smaller file should have. 
#    A good starting point is between 10,000 and 50,000. Let's use 20,000.
lines_per_file = 20000

# 3. The directory where your input file is and where outputs will be saved.
dataset_dir = "dataset"
# --- END OF SETTINGS ---


# --- Main script logic (no need to change below) ---
input_file_path = os.path.join(dataset_dir, input_file_name)

try:
    # Use pandas for robust CSV reading
    print(f"Reading the large file: {input_file_path}...")
    df = pd.read_csv(input_file_path)
    print("File read successfully.")
    header = list(df.columns)
    num_rows = len(df)
    
    # Calculate how many smaller files we'll create
    num_files = (num_rows // lines_per_file) + 1
    print(f"Total rows: {num_rows}. This will be split into {num_files} smaller files.")

    for i in range(num_files):
        start_row = i * lines_per_file
        end_row = start_row + lines_per_file
        
        # Get the chunk of data
        chunk_df = df[start_row:end_row]
        
        if len(chunk_df) == 0:
            continue

        # Define the new filename
        output_file_name = f"flight_{i+1:03d}.csv"
        output_file_path = os.path.join(dataset_dir, output_file_name)
        
        # Save the chunk to a new CSV file
        print(f"Creating {output_file_path}...")
        chunk_df.to_csv(output_file_path, index=False)

    print("\nSplitting complete!")
    print(f"IMPORTANT: Now, remove the original large file '{input_file_name}' from the '{dataset_dir}' folder.")

except FileNotFoundError:
    print(f"ERROR: The file '{input_file_path}' was not found. Make sure the 'input_file_name' is correct and the file is in the 'dataset' folder.")
except Exception as e:
    print(f"An error occurred: {e}")