# Federated Learning over DDS

This repository contains the core training code for a federated learning setup over CycloneDDS.

## Dataset

Download the dataset from:

[Google Drive Dataset Folder](https://drive.google.com/drive/folders/1CK7iPw67bpgF1v6SP82HhfSxxwUQY76k?usp=sharing)

After download, place files inside the local `Dataset/` folder with these exact names:

- `global_train.csv` (required)
- `global_test.csv` (optional)
- `new_label_encoder.pkl` (optional)

The training entrypoint expects:

- `Dataset/global_train.csv`

## Setup

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Training

```bash
python main.py
```

This launches:

- one FL server (`fl_server.py`)
- multiple FL clients (`fl_client.py`)

## Multi-Device Run (1 Server + N Clients)

Yes, this code supports running across multiple devices on the same local network (for example: 1 server device + 4 client devices).

Important:

- `main.py` is for single-machine orchestration.
- For multi-device mode, run `fl_server.py` and `fl_client.py` manually.

### 1) Prepare split client data files

On one machine, generate client files:

```bash
python -c "from main import process_and_split_data; process_and_split_data()"
```

This creates:

- `temp_client_data/client_1.pt`
- `temp_client_data/client_2.pt`
- `temp_client_data/client_3.pt`
- `temp_client_data/client_4.pt`
- `temp_client_data/client_5.pt`

Copy one `.pt` file to each client device (for 4 clients, use `client_1.pt` to `client_4.pt`).

### 2) Start server on server device

```bash
python fl_server.py --dim 54 --classes 9
```

### 3) Start one client process on each client device

Example commands:

```bash
python fl_client.py --id C1 --data temp_client_data/client_1.pt --dim 54 --classes 9
python fl_client.py --id C2 --data temp_client_data/client_2.pt --dim 54 --classes 9
python fl_client.py --id C3 --data temp_client_data/client_3.pt --dim 54 --classes 9
python fl_client.py --id C4 --data temp_client_data/client_4.pt --dim 54 --classes 9
```

### 4) Network requirements

- All devices must be on the same LAN/Wi-Fi.
- Use the same `DOMAIN_ID` in `fl_shared.py` on all devices (current value: `7`).
- Allow Python/CycloneDDS traffic through firewall on all devices.
