# file: fl_shared.py
import torch
import torch.nn as nn
import io
import time
import csv
import os
from dataclasses import dataclass, field
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import sequence, uint8
from cyclonedds.core import Qos, Policy
from cyclonedds.util import duration





# --- 1. DDS Topic Configurations ---
DOMAIN_ID = 7
TOPIC_LOCAL = "LocalUpdate"
TOPIC_GLOBAL = "GlobalModel"

# --- 2. DDS IDL Definitions ---
@dataclass
class LocalUpdate(IdlStruct):
    client_id: str = ""
    round_id: int = 0
    sample_count: int = 0
    payload: sequence[uint8] = field(default_factory=list)
    # NEW: Timestamp for latency calculation
    timestamp: float = 0.0 

@dataclass
class GlobalModel(IdlStruct):
    round_id: int = 0
    payload: sequence[uint8] = field(default_factory=list)
    notes: str = ""
    # NEW: Timestamp for latency calculation
    timestamp: float = 0.0

# ... (Keep the rest of the file: SimpleIDS, serialize, deserialize exactly as they were) ...
class SimpleIDS(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(SimpleIDS, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.network(x)

def serialize_model_weights(model):
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return list(buffer.getvalue())

def deserialize_model_weights(model, byte_list):
    buffer = io.BytesIO(bytes(byte_list))
    state_dict = torch.load(buffer, map_location='cpu') 
    model.load_state_dict(state_dict)
    return model

# --- NEW: Metrics Logger Class ---
class MetricsLogger:
    def __init__(self, identity):
        self.identity = identity
        # Create a 'metrics' folder if it doesn't exist
        if not os.path.exists("metrics"):
            os.makedirs("metrics", exist_ok=True)
            
        self.filename = os.path.join("metrics", f"metrics_{identity}.csv")
        
        # Initialize CSV with headers if file is new
        if not os.path.exists(self.filename):
            with open(self.filename, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "round_id", "latency_ms", "throughput_kbps", "loss", "event_type"])

    def log(self, round_id, latency, throughput, loss_val, event_type="update"):
        """
        latency: in seconds
        throughput: in kbps
        loss_val: training loss (optional, can be 0 if not applicable)
        """
        with open(self.filename, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                time.time(), 
                round_id, 
                latency * 1000,   # Convert to ms
                throughput, 
                loss_val,
                event_type
            ])

# ... existing code ...

def get_dds_qos():
    """
    Returns a QoS profile that supports 'Late Joiners'.
    TransientLocal: Stores the last message so new clients get it immediately.
    """
    return Qos(
        Policy.Reliability.Reliable(duration(seconds=10)),
        Policy.History.KeepLast(1),  # We only need the latest model
        Policy.Durability.TransientLocal # <--- CRITICAL FIX
    )
