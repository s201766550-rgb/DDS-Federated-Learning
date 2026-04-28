# file: fl_client.py
# ... (imports remain the same) ...
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import time
import argparse
from cyclonedds.domain import DomainParticipant
from cyclonedds.topic import Topic
from cyclonedds.sub import DataReader
from cyclonedds.pub import DataWriter
from cyclonedds.core import Qos, Policy
from cyclonedds.util import duration
import fl_shared as fl

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    # ... (Keep existing implementation) ...
    model.train()
    total_loss = 0
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def run_client(client_id, dataset_path, input_dim, num_classes):
    print(f"[{client_id}] Starting Client Node...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. Load Data (Keep same)
    data = torch.load(dataset_path)
    X_train, y_train = data['X'], data['y']
    dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 2. Initialize Model
    model = fl.SimpleIDS(input_dim, num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.0001, momentum=0.9)

    # 3. DDS Setup (Use separate QoS per topic)
    participant = DomainParticipant(fl.DOMAIN_ID)
    t_local  = Topic(participant, fl.TOPIC_LOCAL, fl.LocalUpdate)
    t_global = Topic(participant, fl.TOPIC_GLOBAL, fl.GlobalModel)

    # LocalUpdate (client -> server): KeepAll history
    qos_local = Qos(
        Policy.Reliability.Reliable(duration(seconds=10)),
        Policy.History.KeepAll,
        Policy.Durability.TransientLocal
    )

    # GlobalModel (server -> client): reuse shared QoS (KeepLast(1) + TransientLocal)
    qos_global = fl.get_dds_qos()

    writer = DataWriter(participant, t_local, qos=qos_local)
    reader = DataReader(participant, t_global, qos=qos_global)
    # 4. Initialize Metrics Logger

    logger = fl.MetricsLogger(client_id)

    # --- NEW: SYNCHRONIZATION PHASE ---
    print(f"[{client_id}] Waiting for Server connection and Global Model...")
    
    current_round = 0 # Will be set by server
    
    # Block until we receive the first model from Server
    # Because of TransientLocal QoS, if the server is already running, 
    # we get the message immediately.
    while current_round == 0:
        samples = reader.take(1)
        if samples:
            for sample in samples:
                print(f"[{client_id}] Synced with Server! Starting at Round {sample.round_id}")
                model = fl.deserialize_model_weights(model, sample.payload)
                model.to(device)
                current_round = sample.round_id
        else:
            time.sleep(1) # Wait for server
            
    # --- MAIN LOOP ---
    try:
        while True:
            print(f"[{client_id}] Training Round {current_round}...")
            
            # 1. TRAIN
            loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            print(f"[{client_id}] Round {current_round} Loss: {loss:.4f}")
            logger.log(current_round, 0, 0, loss, "training")

            # 2. SEND UPDATE
            weights_bytes = fl.serialize_model_weights(model)
            msg = fl.LocalUpdate(
                client_id=client_id, 
                round_id=current_round, # Send update for the CURRENT synced round
                sample_count=len(y_train), 
                payload=weights_bytes,
                timestamp=time.time()
            )
            writer.write(msg)
            print(f"[{client_id}] Sent update for Round {current_round}. Waiting for next round...")

            # 3. WAIT FOR NEXT GLOBAL MODEL
            next_round_target = current_round + 1
            got_next_model = False
            
            while not got_next_model:
                samples = reader.take(10)
                for sample in samples:
                    # Look for the round strictly higher than current
                    if sample.round_id >= next_round_target:
                        print(f"[{client_id}] Received Global Model for Round {sample.round_id}")
                        
                        # Metrics
                        recv_time = time.time()
                        latency = recv_time - sample.timestamp
                        throughput = (len(sample.payload) * 8) / (latency * 1000) if latency > 0 else 0
                        
                        logger.log(sample.round_id, latency, throughput, 0, "download_global")

                        # Update Model
                        model = fl.deserialize_model_weights(model, sample.payload)
                        model.to(device)
                        
                        # Update Round ID
                        current_round = sample.round_id
                        got_next_model = True
                        break
                
                if not got_next_model:
                    time.sleep(0.05)

    except KeyboardInterrupt:
        print(f"[{client_id}] Stopped.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str, required=True)
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--dim", type=int, default=54)
    parser.add_argument("--classes", type=int, default=9)
    args = parser.parse_args()
    
    run_client(args.id, args.data, args.dim, args.classes)
