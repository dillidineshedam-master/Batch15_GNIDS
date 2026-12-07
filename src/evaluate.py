import os
import sys
import json
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    roc_curve, auc, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score
)

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_pipeline import DualEngineFedGNIDS, collect_predictions


def evaluate_and_generate_artifacts(output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cpu")
    print("\n[2/6] GENERATING BLIND METRICS, ROC CURVE & CONFUSION MATRIX")

    test_data = torch.load("data/processed/real_test_benchmark.pt", weights_only=False, map_location=device)
    with open("results/checkpoints/calibration_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    theta = float(meta["theta_val_youden"])

    model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device)
    model.load_state_dict(torch.load("results/checkpoints/hybrid_dual_engine_gnids.pt", weights_only=False, map_location=device))
    _, all_probs, all_labels = collect_predictions(model, test_data, device)

    preds = (all_probs >= theta).astype(int)
    acc = accuracy_score(all_labels, preds)
    prec = precision_score(all_labels, preds, zero_division=0)
    rec = recall_score(all_labels, preds, zero_division=0)
    f1 = f1_score(all_labels, preds, zero_division=0)
    fpr_arr, tpr_arr, _ = roc_curve(all_labels, all_probs)
    roc_auc_val = auc(fpr_arr, tpr_arr)
    cm = confusion_matrix(all_labels, preds)
    tn, fp, fn, tp = cm.ravel()
    far = fp / (fp + tn)
    fnr = fn / (fn + tp)

    print("=" * 80)
    print(f"  Val-Calibrated Theta (Youden) : {theta:.4f}")
    print(f"  ROC-AUC Score                 : {roc_auc_val:.4f}")
    print(f"  Detection Accuracy            : {acc*100:.2f}%")
    print(f"  Precision                     : {prec:.4f}")
    print(f"  Intrusion Recall              : {rec*100:.2f}% ({tp:,} / {tp+fn:,} caught)")
    print(f"  F1-Score                      : {f1:.4f}")
    print(f"  False Positive Rate (FAR)     : {far*100:.2f}% (TN={tn:,}, FP={fp:,})")
    print(f"  False Negative Rate (FNR)     : {fnr*100:.2f}% (FN={fn:,}, TP={tp:,})")
    print("=" * 80)

    plt.figure(figsize=(6.4, 5.0), dpi=300)
    sns.set_style("whitegrid")
    plt.plot(fpr_arr, tpr_arr, color="#0056b3", lw=2.4, label=f"Fed-GNIDS (AUC = {roc_auc_val:.4f})")
    plt.scatter([far], [rec], color="#d62728", s=90, zorder=5,
                label=f"Val-Calibrated ($\\theta={theta:.4f}$, TPR={rec*100:.1f}%)")
    plt.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.3, linestyle="--")
    plt.xlim([-0.02, 1.02])
    plt.ylim([-0.02, 1.02])
    plt.xlabel("False Positive Rate (FPR)", fontsize=11, fontweight="bold")
    plt.ylabel("True Positive Rate (TPR)", fontsize=11, fontweight="bold")
    plt.title("UNSW-NB15 ROC Curve (24,000 Blind Test Flows)", fontsize=11.5, fontweight="bold")
    plt.legend(loc="lower right", fontsize=9.5, frameon=True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ieee_roc_curve.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(5.6, 4.6), dpi=300)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Benign", "Attack"], yticklabels=["Benign", "Attack"],
                annot_kws={"size": 13, "weight": "bold"})
    plt.title(f"Blind Test Confusion Matrix ($\\theta={theta:.4f}$)", fontsize=11.5, fontweight="bold")
    plt.xlabel("Predicted Label", fontsize=11, fontweight="bold")
    plt.ylabel("Ground Truth Label", fontsize=11, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "ieee_confusion_matrix.png"), dpi=300)
    plt.close()
    print("[+] Saved results/ieee_roc_curve.png & results/ieee_confusion_matrix.png")


if __name__ == "__main__":
    evaluate_and_generate_artifacts()
