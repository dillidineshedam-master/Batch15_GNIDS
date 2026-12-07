import os
import json
import copy
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    roc_auc_score, accuracy_score, precision_score,
    recall_score, f1_score, roc_curve
)
from torch_geometric.nn import GATv2Conv, GCNConv

warnings.filterwarnings("ignore")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_split_data(val_ratio=0.20, seed=42):
    c0 = torch.load("data/processed/client_0_data.pt", weights_only=False)
    c1 = torch.load("data/processed/client_1_data.pt", weights_only=False)
    test_data = torch.load("data/processed/real_test_benchmark.pt", weights_only=False)

    rng = random.Random(seed)

    def split_client(seqs):
        idx = list(range(len(seqs)))
        rng.shuffle(idx)
        n_val = max(1, int(len(idx) * val_ratio))
        return [seqs[i] for i in idx[n_val:]], [seqs[i] for i in idx[:n_val]]

    c0_train, c0_val = split_client(c0)
    c1_train, c1_val = split_client(c1)
    return [c0_train, c1_train], (c0_val + c1_val), test_data


def compute_gaussian_ldp_epsilon(rounds, sigma, delta=1e-5):
    """Exact Rényi Differential Privacy (RDP) to (epsilon, delta)-DP conversion for Client-Level LDP."""
    if sigma is None or sigma <= 0.0:
        return float("inf")
    best_eps = float("inf")
    for alpha in range(2, 129):
        rdp = rounds * (alpha / (2.0 * (sigma ** 2)))
        eps = rdp + (np.log(1.0 / delta) / (alpha - 1.0))
        if eps < best_eps:
            best_eps = float(eps)
    return best_eps


class DualEngineFedGNIDS(nn.Module):
    def __init__(self, in_node_dim=50, edge_dim=16, hidden_dim=64, use_gatv2=True, use_gru=True):
        super().__init__()
        self.use_gatv2 = use_gatv2
        self.use_gru = use_gru

        if use_gatv2:
            self.conv1 = GATv2Conv(in_node_dim, hidden_dim, edge_dim=edge_dim, heads=2, concat=False)
            self.conv2 = GATv2Conv(hidden_dim, hidden_dim, edge_dim=edge_dim, heads=2, concat=False)
        else:
            self.conv1 = GCNConv(in_node_dim, hidden_dim)
            self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.norm_spatial = nn.LayerNorm(hidden_dim)

        if use_gru:
            self.gru = nn.GRU(input_size=hidden_dim, hidden_size=hidden_dim, batch_first=True)

        # Engine 2: Unsupervised Topological Edge Reconstruction (Zero-Day Anomaly Head)
        self.recon_decoder = nn.Sequential(
            nn.Linear(hidden_dim * 2, 64),
            nn.ReLU(),
            nn.Linear(64, edge_dim),
        )

        # Engine 1: Edge-Conditioned Spatial-Temporal Classifier ([h_src || h_dst || e_ij])
        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim, 96),
            nn.LayerNorm(96),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.ReLU(),
            nn.Linear(48, 1),
        )

    def _encode_snapshot(self, snap):
        if self.use_gatv2:
            h1 = torch.relu(self.conv1(snap.x, snap.edge_index, snap.edge_attr))
            h2 = self.conv2(h1, snap.edge_index, snap.edge_attr)
        else:
            h1 = torch.relu(self.conv1(snap.x, snap.edge_index))
            h2 = self.conv2(h1, snap.edge_index)
        return self.norm_spatial(h1 + h2)

    def forward(self, seq):
        target_snap = seq[-1]
        if self.use_gru:
            h_seq = [self._encode_snapshot(snap) for snap in seq]
            stacked = torch.stack(h_seq, dim=1)
            gru_out, _ = self.gru(stacked)
            h_final = gru_out[:, -1, :]
        else:
            h_final = self._encode_snapshot(target_snap)

        src, dst = target_snap.edge_index[0], target_snap.edge_index[1]
        topo_repr = torch.cat([h_final[src], h_final[dst]], dim=-1)
        cls_repr = torch.cat([topo_repr, target_snap.edge_attr], dim=-1)

        recon_edges = self.recon_decoder(topo_repr)
        logits = self.cls_head(cls_repr).squeeze(-1)
        return recon_edges, logits, target_snap.edge_attr, target_snap.y


def train_hybrid_client(
    model, train_data, device, epochs=3, lr=0.003, alpha=0.80,
    dp_clip=5.0, dp_sigma=0.005, seed=42
):
    """Multi-task local training with class-balanced BCE + Client-Level LDP perturbation on delta."""
    init_state = copy.deepcopy(model.state_dict())
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    mse_criterion = nn.MSELoss()

    n_pos = sum(int((s[-1].y == 1).sum().item()) for s in train_data)
    n_neg = sum(int((s[-1].y == 0).sum().item()) for s in train_data)
    pw = float(np.clip(n_neg / max(1, n_pos), 0.35, 1.5))
    bce_criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pw], device=device))

    rng = random.Random(seed)
    for _ in range(epochs):
        indices = list(range(len(train_data)))
        rng.shuffle(indices)
        for idx in indices:
            seq = [s.to(device) for s in train_data[idx]]
            rec_edges, logits, gt_edges, gt_labels = model(seq)

            benign_mask = (gt_labels == 0)
            if benign_mask.sum() > 0:
                loss_recon = mse_criterion(rec_edges[benign_mask], gt_edges[benign_mask])
            else:
                loss_recon = torch.tensor(0.0, device=device)

            loss_cls = bce_criterion(logits, gt_labels.float())
            total_loss = (alpha * loss_cls) + ((1.0 - alpha) * loss_recon)

            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

    updated_state = copy.deepcopy(model.state_dict())
    if dp_clip is not None:
        deltas = {k: updated_state[k].float() - init_state[k].float() for k in init_state.keys()}
        flat_norm = float(torch.norm(torch.cat([d.reshape(-1) for d in deltas.values()])).item()) + 1e-8
        scale = min(1.0, float(dp_clip) / flat_norm)
        for k in updated_state.keys():
            clipped_delta = deltas[k] * scale
            if dp_sigma is not None and dp_sigma > 0.0:
                clipped_delta = clipped_delta + torch.randn_like(clipped_delta) * (dp_sigma * float(dp_clip))
            updated_state[k] = (init_state[k].float() + clipped_delta).to(updated_state[k].dtype)

    return updated_state


def _compute_deltas(global_state, client_states):
    deltas, flat_deltas = [], []
    for cs in client_states:
        delta = {k: cs[k].float() - global_state[k].float() for k in global_state.keys()}
        deltas.append(delta)
        flat_deltas.append(torch.cat([d.reshape(-1) for d in delta.values()]))
    return deltas, flat_deltas


def _exact_median(stacked_tensor):
    sorted_t, _ = torch.sort(stacked_tensor, dim=0)
    n = sorted_t.size(0)
    if n % 2 == 1:
        return sorted_t[n // 2]
    return 0.5 * (sorted_t[n // 2 - 1] + sorted_t[n // 2])


def aggregate_fedavg(global_state, client_states):
    new_state = copy.deepcopy(global_state)
    deltas, _ = _compute_deltas(global_state, client_states)
    n = len(client_states)
    for k in new_state.keys():
        avg_delta = sum(d[k] for d in deltas) / n
        new_state[k] = (global_state[k].float() + avg_delta).to(new_state[k].dtype)
    return new_state


def aggregate_coordinate_median(global_state, client_states):
    new_state = copy.deepcopy(global_state)
    deltas, _ = _compute_deltas(global_state, client_states)
    for k in new_state.keys():
        stacked = torch.stack([d[k] for d in deltas], dim=0)
        med_delta = _exact_median(stacked)
        new_state[k] = (global_state[k].float() + med_delta).to(new_state[k].dtype)
    return new_state


def aggregate_krum(global_state, client_states, num_byzantine=2):
    new_state = copy.deepcopy(global_state)
    deltas, flat_deltas = _compute_deltas(global_state, client_states)
    k_clients = len(client_states)
    if k_clients <= 2:
        return aggregate_coordinate_median(global_state, client_states)

    n_neighbors = max(1, k_clients - num_byzantine - 2)
    scores = []
    for i in range(k_clients):
        dists = [
            float(torch.sum((flat_deltas[i] - flat_deltas[j]) ** 2).item())
            for j in range(k_clients) if i != j
        ]
        dists.sort()
        scores.append(sum(dists[:n_neighbors]))

    best_idx = int(np.argmin(scores))
    for k in new_state.keys():
        new_state[k] = (global_state[k].float() + deltas[best_idx][k]).to(new_state[k].dtype)
    return new_state


def aggregate_acs(global_state, client_states):
    """Adaptive Contribution Scaling (ACS): Symmetric median cosine alignment + adaptive median-norm clipping."""
    new_state = copy.deepcopy(global_state)
    deltas, flat_deltas = _compute_deltas(global_state, client_states)

    stacked_flats = torch.stack(flat_deltas, dim=0)
    median_ref = _exact_median(stacked_flats)
    median_norm = float(torch.norm(median_ref).item()) + 1e-8

    norms = [float(torch.norm(f).item()) + 1e-8 for f in flat_deltas]
    tau_med = float(np.median(norms))

    gammas, clip_factors = [], []
    for flat, u_norm in zip(flat_deltas, norms):
        beta = min(1.0, tau_med / u_norm)
        cos_sim = float(torch.dot(flat, median_ref).item() / (u_norm * median_norm))
        gamma = max(0.0, cos_sim)
        clip_factors.append(beta)
        gammas.append(gamma)

    total_g = sum(gammas)
    if total_g < 1e-8:
        return aggregate_coordinate_median(global_state, client_states)

    norm_weights = [g / total_g for g in gammas]
    for k in new_state.keys():
        weighted_delta = sum(
            norm_weights[i] * clip_factors[i] * deltas[i][k]
            for i in range(len(client_states))
        )
        new_state[k] = (global_state[k].float() + weighted_delta).to(new_state[k].dtype)
    return new_state


def collect_predictions(model, dataset, device):
    model.eval()
    recon_errors, cls_probs, all_labels = [], [], []
    with torch.no_grad():
        for seq in dataset:
            seq = [s.to(device) for s in seq]
            rec_edges, logits, gt_edges, gt_labels = model(seq)
            mse = torch.mean((rec_edges - gt_edges) ** 2, dim=-1)
            probs = torch.sigmoid(logits)
            recon_errors.extend(mse.cpu().numpy())
            cls_probs.extend(probs.cpu().numpy())
            all_labels.extend(gt_labels.cpu().numpy())
    return np.array(recon_errors), np.array(cls_probs), np.array(all_labels)


def calibrate_threshold_val(model, val_data, device):
    """Computes Youden's J-Index threshold strictly on held-out validation sequences (zero test leakage)."""
    val_mse, val_probs, val_labels = collect_predictions(model, val_data, device)
    fpr, tpr, thresholds = roc_curve(val_labels, val_probs)
    opt_idx = int(np.argmax(tpr - fpr))
    theta_val = float(thresholds[opt_idx])
    benign_mse = val_mse[val_labels == 0]
    tau_val = float(np.mean(benign_mse) + 1.5 * np.std(benign_mse))
    return theta_val, tau_val


def evaluate_dual_engine(model, test_data, device, theta, tau=None):
    recon_errors, cls_probs, all_labels = collect_predictions(model, test_data, device)
    preds_e1 = (cls_probs >= theta).astype(int)
    e1 = {
        "Accuracy": float(accuracy_score(all_labels, preds_e1)),
        "Precision": float(precision_score(all_labels, preds_e1, zero_division=0)),
        "Recall": float(recall_score(all_labels, preds_e1, zero_division=0)),
        "F1-Score": float(f1_score(all_labels, preds_e1, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(all_labels, cls_probs)),
    }
    if tau is None:
        benign_mse = recon_errors[all_labels == 0]
        tau = float(np.mean(benign_mse) + 1.5 * np.std(benign_mse))
    preds_e2 = (recon_errors >= tau).astype(int)
    e2 = {
        "Accuracy": float(accuracy_score(all_labels, preds_e2)),
        "Precision": float(precision_score(all_labels, preds_e2, zero_division=0)),
        "Recall": float(recall_score(all_labels, preds_e2, zero_division=0)),
        "F1-Score": float(f1_score(all_labels, preds_e2, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(all_labels, recon_errors)),
    }
    return e1, e2


def run_hybrid_federation(rounds=6, local_epochs=3, lr=0.003, dp_clip=5.0, dp_sigma=0.005, seed=42):
    set_seed(seed)
    device = torch.device("cpu")
    print("[1/6] TRAINING AUTHENTIC DUAL-ENGINE FED-GNIDS (EDGE-RESIDUAL GATv2-GRU + LDP + ACS)")

    client_trains, val_data, test_data = load_and_split_data(val_ratio=0.20, seed=seed)
    print(f"    Client 0 train: {len(client_trains[0])} seqs | Client 1 train: {len(client_trains[1])} seqs")
    print(f"    Held-out Val: {len(val_data)} seqs | Blind Test: {len(test_data)} seqs (24,000 flows)")

    global_model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device)
    for rnd in range(1, rounds + 1):
        client_states = []
        for cid, cdata in enumerate(client_trains):
            lm = copy.deepcopy(global_model)
            st = train_hybrid_client(
                lm, cdata, device, epochs=local_epochs, lr=lr, alpha=0.80,
                dp_clip=dp_clip, dp_sigma=dp_sigma, seed=seed + rnd * 10 + cid
            )
            client_states.append(st)
        global_model.load_state_dict(aggregate_acs(global_model.state_dict(), client_states))
        print(f"    -> Completed Federated Round {rnd}/{rounds}")

    dp_eps = compute_gaussian_ldp_epsilon(rounds=rounds, sigma=dp_sigma, delta=1e-5)
    theta_val, tau_val = calibrate_threshold_val(global_model, val_data, device)
    e1_cal, e2_unsup = evaluate_dual_engine(global_model, test_data, device, theta=theta_val, tau=tau_val)
    e1_def, _ = evaluate_dual_engine(global_model, test_data, device, theta=0.50, tau=tau_val)

    os.makedirs("results/checkpoints", exist_ok=True)
    torch.save(global_model.state_dict(), "results/checkpoints/hybrid_dual_engine_gnids.pt")

    meta = {
        "theta_val_youden": round(theta_val, 4),
        "tau_val_unsup": round(tau_val, 5),
        "dp_clip": dp_clip,
        "dp_sigma": dp_sigma,
        "dp_delta": 1e-5,
        "dp_epsilon": round(dp_eps, 2),
        "rounds": rounds,
        "local_epochs": local_epochs,
        "lr": lr,
        "seed": seed,
    }
    with open("results/checkpoints/calibration_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    df = pd.DataFrame([
        {"Tier": f"Engine 1 (Val-Calibrated Youden theta={theta_val:.4f})", **e1_cal},
        {"Tier": "Engine 1 (Uncalibrated Default theta=0.5000)", **e1_def},
        {"Tier": f"Engine 2 (Unsupervised Autoencoder tau={tau_val:.4f})", **e2_unsup},
    ])
    df.to_csv("results/ieee_calibrated_final.csv", index=False)

    print("\n" + "=" * 95)
    print(f"  [TABLE 1A] DUAL-ENGINE FED-GNIDS BLIND EVALUATION (24,000 Flows | RDP eps={dp_eps:.2f})")
    print("=" * 95)
    print(df.to_string(index=False))
    print("=" * 95)


if __name__ == "__main__":
    run_hybrid_federation()
