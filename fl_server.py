# file: fl_server.py
import time
import torch
import argparse
import os
import io
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import DataReader
from cyclonedds.pub import DataWriter
from cyclonedds.core import Qos, Policy
from cyclonedds.util import duration
import fl_shared as fl

# --- CONFIGURATION ---
# Ensure this path exists or is created
SAVE_DIR = "global_model_checkpoints" 

def count_alive_publishers(reader: DataReader) -> int:
    """Counts currently connected clients (DataWriters)."""
    if hasattr(reader, "matched_pub"):
        return len(reader.matched_pub)
    if hasattr(reader, "get_matched_publications"):
        return len(reader.get_matched_publications())
    return 0

def federated_average(updates, base_model):
    """Aggregates weights using Federated Averaging."""
    avg_state_dict = None
    total_samples = sum(u['samples'] for u in updates)

    for update in updates:
        client_weights = torch.load(io.BytesIO(bytes(update['payload'])), map_location='cpu')
        n_samples = update['samples']
        weight = n_samples / total_samples

        if avg_state_dict is None:
            avg_state_dict = {}
            for key in client_weights.keys():
                avg_state_dict[key] = client_weights[key] * weight
        else:
            for key in client_weights.keys():
                avg_state_dict[key] += client_weights[key] * weight

    base_model.load_state_dict(avg_state_dict)
    return base_model

def run_server(input_dim, num_classes):
    print(f"[Server] Starting... Saving models to: {SAVE_DIR}")

    if not os.path.exists(SAVE_DIR):
        os.makedirs(SAVE_DIR)

    # 1. Initialize Logger
    logger = fl.MetricsLogger("Server")

    # 2. DDS Setup
    participant = DomainParticipant(fl.DOMAIN_ID)
    t_local = Topic(participant, fl.TOPIC_LOCAL, fl.LocalUpdate)
    t_global = Topic(participant, fl.TOPIC_GLOBAL, fl.GlobalModel)

    qos_local = Qos(
        Policy.Reliability.Reliable(duration(seconds=10)),
        Policy.History.KeepAll,
        Policy.Durability.TransientLocal
    )

    qos_global = Qos(
        Policy.Reliability.Reliable(duration(seconds=10)),
        Policy.History.KeepLast(1),
        Policy.Durability.TransientLocal
    )

    reader = DataReader(participant, t_local, qos=qos_local)
    writer = DataWriter(participant, t_global, qos=qos_global)


    global_model = fl.SimpleIDS(input_dim, num_classes)
    current_round = 1

    # --- Initial Broadcast ---
    print(f"[Server] Broadcasting Initial Global Model (Round {current_round})...")
    serialized_weights = fl.serialize_model_weights(global_model)
    msg = fl.GlobalModel(
        round_id=current_round,
        payload=serialized_weights,
        notes="Initial",
        timestamp=time.time()
    )
    writer.write(msg)
    
    # Save Initial Model
    torch.save(global_model.state_dict(), os.path.join(SAVE_DIR, f"model_round_{current_round}.pt"))

    try:
        while True:
            print(f"\n[Server] --- Waiting for Updates for Round {current_round} ---")

            # 3. Dynamic Discovery (Handles Dropouts)
            time.sleep(2)
            alive_clients = count_alive_publishers(reader)

            if alive_clients == 0:
                print("[Server] No clients connected. Waiting...")
                time.sleep(2)
                continue

            print(f"[Server] Expecting updates from {alive_clients} clients...")
            
            updates_received = []
            
            # 4. Receive Loop (Waits for ALL alive clients)
            while len(updates_received) < alive_clients:
                samples = reader.take(100)
                for sample in samples:
                    if sample.round_id == current_round:
                        # Check if we already have an update from this client ID
                        existing = [u for u in updates_received if u['client_id'] == sample.client_id]
                        if not existing:
                            # --- METRICS CALCULATION ---
                            recv_time = time.time()
                            latency = recv_time - sample.timestamp
                            payload_size = len(sample.payload)
                            throughput_kbps = (payload_size * 8) / (latency * 1000) if latency > 0 else 0

                            print(f"   [Server] Recv {sample.client_id} | Latency: {latency * 1000:.2f}ms")

                            logger.log(current_round, latency, throughput_kbps, 0, f"recv_{sample.client_id}")

                            updates_received.append({
                                'client_id': sample.client_id,
                                'samples': sample.sample_count,
                                'payload': sample.payload
                            })
                            print(f"[Server] Progress: {len(updates_received)}/{alive_clients}")

                # Check if a client dropped out WHILE we were waiting
                current_connected = count_alive_publishers(reader)
                if current_connected < alive_clients:
                    print(f"[Server] Alert: Client dropout detected! Adjusting target {alive_clients} -> {current_connected}")
                    alive_clients = current_connected
                
                time.sleep(0.05)

            # 5. Aggregation Phase
            if len(updates_received) > 0:
                print("[Server] Aggregating model...")
                global_model = federated_average(updates_received, global_model)

                next_round_id = current_round + 1

                # 6. SAVE MODEL TO DISK (New Requirement)
                save_path = os.path.join(SAVE_DIR, f"model_round_{next_round_id}.pt")
                torch.save(global_model.state_dict(), save_path)
                print(f"[Server] Saved Checkpoint: {save_path}")

                # 7. Broadcast Global Model
                serialized_weights = fl.serialize_model_weights(global_model)
                msg = fl.GlobalModel(
                    round_id=next_round_id,
                    payload=serialized_weights,
                    notes="Aggregated",
                    timestamp=time.time()
                )
                writer.write(msg)

                print(f"[Server] Broadcasted Global Model for Round {next_round_id}")
                current_round += 1
                time.sleep(2)

    except KeyboardInterrupt:
        print("[Server] Shutting down.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dim", type=int, default=54)
    parser.add_argument("--classes", type=int, default=9)
    args = parser.parse_args()

    run_server(args.dim, args.classes)

