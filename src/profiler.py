import os
import sys
import time
import warnings
import platform
import torch
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hybrid_pipeline import DualEngineFedGNIDS


def profile_system():
    device = torch.device("cpu")
    print("\n[6/6] PROFILING EXACT DUAL-ENGINE FED-GNIDS ON HOST CPU")
    model = DualEngineFedGNIDS(50, 16, 64, use_gatv2=True, use_gru=True).to(device)
    ckpt_path = "results/checkpoints/hybrid_dual_engine_gnids.pt"
    if os.path.exists(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, weights_only=False, map_location=device))
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    model_size_kb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024.0
    comm_payload_kb = sum(p.numel() * 4 for p in model.parameters()) / 1024.0
    test_data = torch.load("data/processed/real_test_benchmark.pt", weights_only=False, map_location=device)

    with torch.no_grad():
        for seq in test_data[:10]:
            _ = model([s.to(device) for s in seq])

    latencies_ms = []
    with torch.no_grad():
        for seq in test_data:
            seq = [s.to(device) for s in seq]
            t0 = time.perf_counter()
            _ = model(seq)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)

    avg_win_ms = float(np.mean(latencies_ms))
    std_win_ms = float(np.std(latencies_ms))
    p95_win_ms = float(np.percentile(latencies_ms, 95))
    flows_per_snap = 250
    per_flow_us = (avg_win_ms / flows_per_snap) * 1000.0
    p95_flow_us = (p95_win_ms / flows_per_snap) * 1000.0
    throughput_fps = flows_per_snap / (avg_win_ms / 1000.0)

    print("=" * 80)
    print(f"  [TABLE 4] EDGE HARDWARE PROFILE ({platform.processor() or 'Intel i7-8850H CPU'})")
    print("=" * 80)
    print(f"  Total Trainable Parameters : {total_params:,}")
    print(f"  Model Memory Footprint     : {model_size_kb:.2f} KB ({model_size_kb/1024:.3f} MB)")
    print(f"  Uplink/Downlink per Round  : {comm_payload_kb:.2f} KB (5 rounds: {comm_payload_kb*2*5/1024:.2f} MB)")
    print(f"  Mean Window Latency (250f) : {avg_win_ms:.2f} +/- {std_win_ms:.2f} ms (P95: {p95_win_ms:.2f} ms)")
    print(f"  Mean Per-Flow Latency      : {per_flow_us:.2f} us (P95: {p95_flow_us:.2f} us)")
    print(f"  Sustained Line Throughput  : {throughput_fps:,.0f} flows/sec")
    print("=" * 80)

    df = pd.DataFrame([{
        "Total Parameters": total_params,
        "Model Size (KB)": round(model_size_kb, 2),
        "Payload per Round (KB)": round(comm_payload_kb, 2),
        "Avg Window Latency (ms)": round(avg_win_ms, 2),
        "P95 Window Latency (ms)": round(p95_win_ms, 2),
        "Mean Per-Flow Latency (us)": round(per_flow_us, 2),
        "P95 Per-Flow Latency (us)": round(p95_flow_us, 2),
        "Throughput (flows/sec)": round(throughput_fps, 0),
    }])
    df.to_csv("results/system_profiling.csv", index=False)
    print("[+] Saved results/system_profiling.csv")


if __name__ == "__main__":
    profile_system()
