import os
import sys
import copy
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_pipeline import (
    set_seed, load_and_split_data, DualEngineFedGNIDS,
    train_hybrid_client, aggregate_acs,
    calibrate_threshold_val, evaluate_dual_engine
)


def run_all_benchmarks(output_dir="results", seed=42):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")
    print("\n[3/6] RUNNING FAIR COMPARATIVE BASELINES")

    client_trains, val_data, test_data = load_and_split_data(val_ratio=0.20, seed=seed)
    c0_train, c1_train = client_trains
    with open("results/checkpoints/calibration_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    # 1. Proposed Fed-GNIDS
    fed_model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device)
    fed_model.load_state_dict(torch.load("results/checkpoints/hybrid_dual_engine_gnids.pt", weights_only=False, map_location=device))
    m_gnids, _ = evaluate_dual_engine(fed_model, test_data, device, theta=meta["theta_val_youden"])

    # 2. Local-Only GATv2-GRU (Client 0 Silo Only, Same Objective)
    set_seed(seed)
    local_model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device)
    train_hybrid_client(
        local_model, c0_train, device,
        epochs=meta["rounds"] * meta["local_epochs"], lr=meta["lr"],
        dp_clip=meta["dp_clip"], dp_sigma=meta["dp_sigma"], seed=seed
    )
    theta_loc, _ = calibrate_threshold_val(local_model, val_data, device)
    m_local, _ = evaluate_dual_engine(local_model, test_data, device, theta=theta_loc)

    # 3. Spatial Fed-GCN (Static GCN, No GRU, Same Federated Objective)
    set_seed(seed)
    gcn_model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=False, use_gru=False).to(device)
    for rnd in range(1, meta["rounds"] + 1):
        states = []
        for cid, cdata in enumerate(client_trains):
            lm = copy.deepcopy(gcn_model)
            st = train_hybrid_client(
                lm, cdata, device, epochs=meta["local_epochs"], lr=meta["lr"],
                dp_clip=meta["dp_clip"], dp_sigma=meta["dp_sigma"], seed=seed + rnd * 10 + cid
            )
            states.append(st)
        gcn_model.load_state_dict(aggregate_acs(gcn_model.state_dict(), states))
    theta_gcn, _ = calibrate_threshold_val(gcn_model, val_data, device)
    m_gcn, _ = evaluate_dual_engine(gcn_model, test_data, device, theta=theta_gcn)

    # 4. Centralized Random Forest (Tabular Upper Bound)
    X_train = np.vstack([seq[-1].edge_attr.numpy() for seq in (c0_train + c1_train)])
    y_train = np.concatenate([seq[-1].y.numpy() for seq in (c0_train + c1_train)])
    X_test = np.vstack([seq[-1].edge_attr.numpy() for seq in test_data])
    y_test = np.concatenate([seq[-1].y.numpy() for seq in test_data])

    rf = RandomForestClassifier(n_estimators=100, max_depth=12, random_state=seed, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)
    rf_probs = rf.predict_proba(X_test)[:, 1]
    m_rf = {
        "Accuracy": float(accuracy_score(y_test, rf_pred)),
        "Precision": float(precision_score(y_test, rf_pred, zero_division=0)),
        "Recall": float(recall_score(y_test, rf_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_test, rf_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_test, rf_probs)),
    }

    df = pd.DataFrame([
        {"Method": "Centralized RF (Tabular)", **m_rf},
        {"Method": "Local GATv2-GRU (Silo)", **m_local},
        {"Method": "Spatial Fed-GCN (Static)", **m_gcn},
        {"Method": "Fed-GNIDS (Proposed)", **m_gnids},
    ])

    print("\n" + "=" * 90)
    print("  [TABLE 1B] FAIR COMPARATIVE BASELINE EVALUATION (24,000 BLIND FLOWS)")
    print("=" * 90)
    print(df.to_string(index=False))
    print("=" * 90)
    df.to_csv(os.path.join(output_dir, "benchmark_comparison.csv"), index=False)

    plot_df = df.melt(id_vars="Method", var_name="Metric", value_name="Score")
    plt.figure(figsize=(8.6, 4.6), dpi=300)
    sns.set_style("whitegrid")
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Method",
                palette=["#7f7f7f", "#e67e22", "#1f77b4", "#d62728"])
    plt.ylim(0.0, 1.08)
    plt.title("Fair Comparative Baseline Evaluation on UNSW-NB15", fontsize=12, fontweight="bold")
    plt.ylabel("Score [0.0 – 1.0]", fontsize=11, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ieee_baseline_comparison.png"), dpi=300)
    plt.close()
    print("[+] Saved results/benchmark_comparison.csv & results/ieee_baseline_comparison.png")


if __name__ == "__main__":
    run_all_benchmarks()

