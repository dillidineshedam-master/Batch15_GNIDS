import os
import hashlib
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from sklearn.preprocessing import MinMaxScaler

NUMERICAL_FEATURES = [
    'dur', 'spkts', 'dpkts', 'sbytes', 'dbytes', 'rate',
    'sttl', 'dttl', 'sload', 'dload', 'sloss', 'dloss',
    'sinpkt', 'dinpkt', 'smean', 'dmean'
]


def det_hash(val, num_hosts):
    return int(hashlib.md5(str(val).encode("utf-8")).hexdigest(), 16) % num_hosts


def clean_and_map_df(df, num_hosts=50, scaler=None, is_train=True):
    available_features = [f for f in NUMERICAL_FEATURES if f in df.columns]

    src_hash = df['proto'].astype(str) + "_" + df['state'].astype(str)
    dst_hash = df['service'].astype(str) + "_" + df['sttl'].astype(str)

    df['src_host'] = src_hash.apply(lambda v: det_hash(v, num_hosts)).astype(int)
    df['dst_host'] = dst_hash.apply(lambda v: det_hash(v, num_hosts)).astype(int)

    mask = df['src_host'] == df['dst_host']
    df.loc[mask, 'dst_host'] = (df.loc[mask, 'dst_host'] + 1) % num_hosts

    raw_vals = df[available_features].fillna(0.0).values.astype(np.float64)
    log_vals = np.log1p(np.maximum(raw_vals, 0.0))

    if is_train:
        scaler = MinMaxScaler()
        scaled = scaler.fit_transform(log_vals)
    else:
        scaled = np.clip(scaler.transform(log_vals), 0.0, 1.5)

    df[available_features] = scaled
    label_col = 'label' if 'label' in df.columns else df.columns[-1]
    df['label'] = df[label_col].astype(int)
    return df, available_features, scaler


def build_temporal_graph_snapshots(df, feature_cols, snapshot_size=250, time_window_T=5, num_hosts=50, max_snapshots=300):
    num_snapshots = min(len(df) // snapshot_size, max_snapshots)
    snapshots = []
    feat_dim = len(feature_cols)

    for s_idx in range(num_snapshots):
        batch = df.iloc[s_idx * snapshot_size : (s_idx + 1) * snapshot_size]
        src_arr = batch['src_host'].values.astype(np.int64)
        dst_arr = batch['dst_host'].values.astype(np.int64)
        edge_index = np.stack([src_arr, dst_arr], axis=1)
        edge_attr = batch[feature_cols].values.astype(np.float32)
        edge_labels = batch['label'].values.astype(np.int64)

        # Build [num_hosts, 50] node tensor: 34-dim structural ID + 16-dim aggregated host flow profile
        node_x = np.zeros((num_hosts, 50), dtype=np.float32)
        for n in range(num_hosts):
            node_x[n, n % 34] = 1.0
        counts = np.zeros(num_hosts, dtype=np.float32)
        for u, v, attr in zip(src_arr, dst_arr, edge_attr):
            node_x[u, 34 : 34 + feat_dim] += attr
            node_x[v, 34 : 34 + feat_dim] += 0.5 * attr
            counts[u] += 1.0
            counts[v] += 0.5
        counts[counts == 0.0] = 1.0
        node_x[:, 34 : 34 + feat_dim] /= counts[:, None]

        data = Data(
            x=torch.tensor(node_x, dtype=torch.float32),
            edge_index=torch.tensor(edge_index, dtype=torch.long).t().contiguous(),
            edge_attr=torch.tensor(edge_attr, dtype=torch.float32),
            y=torch.tensor(edge_labels, dtype=torch.long),
            num_nodes=num_hosts,
        )
        snapshots.append(data)

    return [snapshots[i : i + time_window_T] for i in range(len(snapshots) - time_window_T + 1)]


def partition_non_iid(sequences, num_clients=2, alpha=0.5):
    np.random.seed(42)
    num_samples = len(sequences)
    proportions = np.random.dirichlet(np.repeat(alpha, num_clients), size=1)[0]
    counts = (proportions * num_samples).astype(int)
    counts[-1] = num_samples - np.sum(counts[:-1])

    client_splits, start = {}, 0
    for c_id in range(num_clients):
        end = start + counts[c_id]
        client_splits[c_id] = sequences[start:end]
        print(f"    -> Client {c_id}: Assigned {len(client_splits[c_id])} sequences")
        start = end
    return client_splits


def main():
    train_path = "data/raw/UNSW_NB15_training-set.csv"
    test_path = "data/raw/UNSW_NB15_testing-set.csv"
    save_dir = "data/processed"
    os.makedirs(save_dir, exist_ok=True)

    print("[*] Processing UNSW-NB15 Training Set (Log1p + Topological Node Profiles + MD5)...")
    df_train = pd.read_csv(train_path).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_train, features, scaler = clean_and_map_df(df_train, is_train=True)
    train_sequences = build_temporal_graph_snapshots(df_train, features, max_snapshots=300)
    client_splits = partition_non_iid(train_sequences, num_clients=2, alpha=0.5)

    for c_id, seqs in client_splits.items():
        torch.save(seqs, os.path.join(save_dir, f"client_{c_id}_data.pt"))

    print("[*] Processing Official UNSW-NB15 Testing Set (Blind Transform)...")
    df_test = pd.read_csv(test_path).sample(frac=1.0, random_state=42).reset_index(drop=True)
    df_test, _, _ = clean_and_map_df(df_test, scaler=scaler, is_train=False)
    test_sequences = build_temporal_graph_snapshots(df_test, features, max_snapshots=100)

    total_attacks = sum([(seq[-1].y == 1).sum().item() for seq in test_sequences])
    total_normal = sum([(seq[-1].y == 0).sum().item() for seq in test_sequences])
    print(f"[+] Ground-Truth Test Slice: {total_normal:,} Normal Flows, {total_attacks:,} Attack Flows")
    torch.save(test_sequences, os.path.join(save_dir, "real_test_benchmark.pt"))
    print("[SUCCESS] Topological Log1p Preprocessing Completed.")


if __name__ == "__main__":
    main()
