import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
import subprocess
import time
import os
import sys
import glob  

# CONFIGURATION
DATASET_PATH = os.path.join("Dataset", "global_train.csv")
NUM_CLIENTS = 5  
TEMP_DIR = "temp_client_data"
METRICS_DIR = "metrics" # <--- NEW: Folder for logs

def process_and_split_data():
    print("--- 1. Loading and Preprocessing Data ---")
    if not os.path.exists(TEMP_DIR):
        os.makedirs(TEMP_DIR)

    # Load Data
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(
            f"Training dataset not found: {DATASET_PATH}\n"
            "Please place your prepared dataset file at: Dataset/global_train.csv"
        )
    df = pd.read_csv(DATASET_PATH)
        
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values
    
    # IID Split using StratifiedKFold
    print(f"--- 2. Splitting Data for {NUM_CLIENTS} Clients (IID) ---")
    skf = StratifiedKFold(n_splits=NUM_CLIENTS, shuffle=True, random_state=42)
    
    client_files = []
    
    for i, (_, client_idx) in enumerate(skf.split(X, y)):
        client_X = torch.tensor(X[client_idx], dtype=torch.float32)
        client_y = torch.tensor(y[client_idx], dtype=torch.long)
        
        # Save subset to file
        filename = os.path.join(TEMP_DIR, f"client_{i+1}.pt")
        torch.save({'X': client_X, 'y': client_y}, filename)
        client_files.append(filename)
        print(f"   -> Saved Client {i+1} data: {len(client_y)} samples")

    return X.shape[1], len(np.unique(y)), client_files

def main():
    # --- 0. Setup & Clean Previous Metrics ---
    print("\n--- 0. Setting up Environment ---")
    if not os.path.exists(METRICS_DIR):
        os.makedirs(METRICS_DIR)
        print(f"   -> Created {METRICS_DIR} folder.")
    else:
        # Remove old CSV files to ensure a fresh plot
        files = glob.glob(os.path.join(METRICS_DIR, "*.csv"))
        for f in files:
            os.remove(f)
        print(f"   -> Cleaned up {len(files)} old metric files.")

    # 1. Prepare Data
    input_dim, num_classes, client_files = process_and_split_data()
    
    print(input_dim, num_classes)


    processes = []

    # 2. Start Server
    print("\n--- 3. Launching Server Process ---")
    server_cmd = [
        sys.executable, "fl_server.py", 
        "--dim", str(input_dim),
        "--classes", str(num_classes)
    ]
    p_server = subprocess.Popen(server_cmd)
    processes.append(p_server)
    
    # Give server a moment to initialize DDS
    time.sleep(3)

    # 3. Start Clients
    print("\n--- 4. Launching Client Processes ---")
    for i in range(NUM_CLIENTS):
        client_id = f"C{i+1}"
        client_cmd = [
            sys.executable, "fl_client.py",
            "--id", client_id,
            "--data", client_files[i],
            "--dim", str(input_dim),
            "--classes", str(num_classes)
        ]
        p_client = subprocess.Popen(client_cmd)
        processes.append(p_client)
        print(f"   -> Launched {client_id}")

    print("\n--- SYSTEM RUNNING (Ctrl+C to Stop) ---")
    try:
        # Keep main process alive while children run
        p_server.wait()
    except KeyboardInterrupt:
        print("\nStopping all processes...")
        for p in processes:
            p.terminate()

if __name__ == "__main__":
    main()
