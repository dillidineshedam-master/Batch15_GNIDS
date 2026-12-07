import os
import sys
import copy
import json
import warnings
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_pipeline import (
    set_seed, load_and_split_data, DualEngineFedGNIDS,
    train_hybrid_client, aggregate_acs,
    calibrate_threshold_val, evaluate_dual_engine
)


def train_and_eval_variant(label, use_gatv2, use_gru, dp_clip, dp_sigma, client_trains, val_data, test_data, meta, device, seed=42):
    set_seed(seed)
    model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=use_gatv2, use_gru=use_gru).to(device)
    for rnd in range(1, meta["rounds"] + 1):
        states = []
        for cid, cdata in enumerate(client_trains):
            lm = copy.deepcopy(model)
            st = train_hybrid_client(
                lm, cdata, device, epochs=meta["local_epochs"], lr=meta["lr"], alpha=0.80,
                dp_clip=dp_clip, dp_sigma=dp_sigma, seed=seed + rnd * 10 + cid
            )
            states.append(st)
        model.load_state_dict(aggregate_acs(model.state_dict(), states))

    theta_val, _ = calibrate_threshold_val(model, val_data, device)
    m, _ = evaluate_dual_engine(model, test_data, device, theta=theta_val)
    print(f"    -> {label:<44} | Acc: {m['Accuracy']*100:5.2f}% | Rec: {m['Recall']*100:5.2f}% | F1: {m['F1-Score']:.4f} | AUC: {m['ROC-AUC']:.4f}")
    return {"Configuration": label, **m}


def run_modular_ablation(output_dir="results", seed=42):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")
    print("\n[5/6] RUNNING AUTHENTIC MODULAR ABLATION STUDY")

    client_trains, val_data, test_data = load_and_split_data(val_ratio=0.20, seed=seed)
    with open("results/checkpoints/calibration_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    full_model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device)
    full_model.load_state_dict(torch.load("results/checkpoints/hybrid_dual_engine_gnids.pt", weights_only=False, map_location=device))
    m_full, _ = evaluate_dual_engine(full_model, test_data, device, theta=meta["theta_val_youden"])
    print(f"    -> {'Full Fed-GNIDS (GATv2 + GRU + DP)':<44} | Acc: {m_full['Accuracy']*100:5.2f}% | Rec: {m_full['Recall']*100:5.2f}% | F1: {m_full['F1-Score']:.4f} | AUC: {m_full['ROC-AUC']:.4f}")

    rows = [{"Configuration": "Full Fed-GNIDS (GATv2 + GRU + DP)", **m_full}]
    rows.append(train_and_eval_variant("w/o Temporal Recurrence (Spatial GATv2 Only)", True, False, meta["dp_clip"], meta["dp_sigma"], client_trains, val_data, test_data, meta, device, seed))
    rows.append(train_and_eval_variant("w/o Dynamic Attention (Static GCN + GRU)", False, True, meta["dp_clip"], meta["dp_sigma"], client_trains, val_data, test_data, meta, device, seed))
    rows.append(train_and_eval_variant("w/o Differential Privacy (No Clip/Noise)", True, True, None, 0.0, client_trains, val_data, test_data, meta, device, seed))

    df = pd.DataFrame(rows)
    print("\n" + "=" * 95)
    print("  [TABLE 3] AUTHENTIC MODULAR ABLATION MATRIX")
    print("=" * 95)
    print(df.to_string(index=False))
    print("=" * 95)
    df.to_csv(os.path.join(output_dir, "ieee_ablation_results.csv"), index=False)

    plot_df = df.melt(id_vars="Configuration", value_vars=["Accuracy", "Recall", "F1-Score", "ROC-AUC"],
                      var_name="Metric", value_name="Score")
    plt.figure(figsize=(8.6, 4.5), dpi=300)
    sns.set_style("whitegrid")
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Configuration",
                palette=["#0056b3", "#e67e22", "#d62728", "#2ca02c"])
    plt.ylim(0.0, 1.08)
    plt.title("Modular Architectural Ablation on UNSW-NB15", fontsize=12, fontweight="bold")
    plt.ylabel("Score [0.0 – 1.0]", fontsize=11, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ieee_ablation_study.png"), dpi=300)
    plt.close()
    print("[+] Saved results/ieee_ablation_results.csv & results/ieee_ablation_study.png")


if __name__ == "__main__":
    run_modular_ablation()

