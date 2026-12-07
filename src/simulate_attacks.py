import os
import sys
import copy
import warnings
import numpy as np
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
    train_hybrid_client, aggregate_fedavg, aggregate_coordinate_median,
    aggregate_krum, aggregate_acs, calibrate_threshold_val, evaluate_dual_engine
)


def partition_k_non_iid(pooled_seqs, k_clients=8, alpha=0.5, seed=42):
    rng = np.random.default_rng(seed)
    props = rng.dirichlet(np.repeat(alpha, k_clients))
    min_per = 10
    rem = len(pooled_seqs) - k_clients * min_per
    extra = (props * rem).astype(int)
    extra[-1] = rem - int(np.sum(extra[:-1]))
    counts = min_per + extra
    splits, start = [], 0
    for c in counts:
        splits.append(pooled_seqs[start : start + int(c)])
        start += int(c)
    return splits


def craft_byzantine_state(global_state, honest_state, attack_type):
    factor = -1.0 if attack_type == "sign_flip" else -20.0
    mal_state = {}
    for k in global_state.keys():
        delta = honest_state[k].float() - global_state[k].float()
        mal_state[k] = (global_state[k].float() + factor * delta).to(global_state[k].dtype)
    return mal_state


def run_scenario(name, agg_name, attack_type, client_splits, val_data, test_data, init_state, device,
                 rounds=6, local_epochs=3, num_byzantine=2, seed=42):
    set_seed(seed)
    model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device)
    model.load_state_dict(copy.deepcopy(init_state))
    k_clients = len(client_splits)

    for rnd in range(1, rounds + 1):
        g_state = copy.deepcopy(model.state_dict())
        client_states = []
        for cid in range(k_clients):
            lm = copy.deepcopy(model)
            honest_st = train_hybrid_client(
                lm, client_splits[cid], device, epochs=local_epochs, lr=0.004,
                alpha=0.6, dp_clip=5.0, dp_sigma=0.005, seed=seed + rnd * 100 + cid
            )
            if attack_type != "none" and cid >= (k_clients - num_byzantine):
                client_states.append(craft_byzantine_state(g_state, honest_st, attack_type))
            else:
                client_states.append(honest_st)

        if agg_name == "fedavg":
            new_state = aggregate_fedavg(g_state, client_states)
        elif agg_name == "median":
            new_state = aggregate_coordinate_median(g_state, client_states)
        elif agg_name == "krum":
            new_state = aggregate_krum(g_state, client_states, num_byzantine=num_byzantine)
        else:
            new_state = aggregate_acs(g_state, client_states)
        model.load_state_dict(new_state)

    theta_val, _ = calibrate_threshold_val(model, val_data, device)
    m, _ = evaluate_dual_engine(model, test_data, device, theta=theta_val)
    print(f"    -> {name:<36} | Acc: {m['Accuracy']*100:5.2f}% | Rec: {m['Recall']*100:5.2f}% | F1: {m['F1-Score']:.4f} | AUC: {m['ROC-AUC']:.4f}")
    return {"Scenario": name, **m}


def run_byzantine_benchmark(output_dir="results", seed=42):
    set_seed(seed)
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")
    print("\n[4/6] RUNNING AUTHENTIC BYZANTINE SIMULATION (K=8 SUBNETS, f=25% ADVERSARIES)")

    client_trains, val_data, test_data = load_and_split_data(val_ratio=0.20, seed=seed)
    k_splits = partition_k_non_iid(client_trains[0] + client_trains[1], k_clients=8, alpha=0.5, seed=seed)
    base_init = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device).state_dict()

    scenarios = [
        ("Clean Baseline (No Attack)", "acs", "none", 0),
        ("FedAvg + Sign-Flip (-1x)", "fedavg", "sign_flip", 2),
        ("FedAvg + Scale-Poison (-20x)", "fedavg", "scale_poison", 2),
        ("Median + Sign-Flip (-1x)", "median", "sign_flip", 2),
        ("Median + Scale-Poison (-20x)", "median", "scale_poison", 2),
        ("Krum + Sign-Flip (-1x)", "krum", "sign_flip", 2),
        ("Krum + Scale-Poison (-20x)", "krum", "scale_poison", 2),
        ("ACS (Proposed) + Sign-Flip (-1x)", "acs", "sign_flip", 2),
        ("ACS (Proposed) + Scale-Poison (-20x)", "acs", "scale_poison", 2),
    ]

    rows = [
        run_scenario(name, agg, atk, k_splits, val_data, test_data, base_init, device, num_byzantine=f_byz, seed=seed)
        for name, agg, atk, f_byz in scenarios
    ]
    df = pd.DataFrame(rows)

    print("\n" + "=" * 95)
    print("  [TABLE 2] AUTHENTIC BYZANTINE ROBUSTNESS MATRIX (K=8, f=25%)")
    print("=" * 95)
    print(df.to_string(index=False))
    print("=" * 95)
    df.to_csv(os.path.join(output_dir, "adversarial_robustness_benchmark.csv"), index=False)

    scale_df = df[df["Scenario"].str.contains("Clean|Scale-Poison")].copy()
    scale_df["Strategy"] = scale_df["Scenario"].str.replace(" + Scale-Poison (-20x)", "", regex=False)
    plot_df = scale_df.melt(id_vars="Strategy", value_vars=["Accuracy", "Recall", "F1-Score", "ROC-AUC"],
                            var_name="Metric", value_name="Score")
    plt.figure(figsize=(8.6, 4.5), dpi=300)
    sns.set_style("whitegrid")
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Strategy",
                palette=["#2ca02c", "#d62728", "#ff7f0e", "#9467bd", "#0056b3"])
    plt.ylim(0.0, 1.08)
    plt.title("Byzantine Resilience Under Inverted 20x Scale-Poisoning (K=8, f=25%)", fontsize=11.5, fontweight="bold")
    plt.ylabel("Score [0.0 – 1.0]", fontsize=11, fontweight="bold")
    plt.legend(loc="lower right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ieee_byzantine_robustness.png"), dpi=300)
    plt.close()
    print("[+] Saved results/adversarial_robustness_benchmark.csv & results/ieee_byzantine_robustness.png")


if __name__ == "__main__":
    run_byzantine_benchmark()

