import logging
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

log = logging.getLogger("bench")


def plot_benchmark_results(res_df: pd.DataFrame, output_path: str) -> None:
    layers = res_df["Storage Layer"].tolist()
    metrics = [
        ("Point-Lookup (ms)", "#2563eb"),
        ("OLAP Scan Raw (ms)", "#10b981"),
        ("Metadata Update Latency (ms)", "#f59e0b"),
    ]
    x = np.arange(len(layers))
    width = 0.25

    fig, (ax_log, ax_lin) = plt.subplots(1, 2, figsize=(15, 6), dpi=150)
    fig.suptitle("SEN12TP Storage Architecture Benchmark", fontsize=14, fontweight="bold")

    for idx, (col, color) in enumerate(metrics):
        vals = res_df[col].astype(float).tolist()
        offset = (idx - 1) * width
        label = col.replace(" Raw", "")

        # log scale prevents the ~2.5s parquet rewrite from squashing sub-20ms bars
        for ax, weight in ((ax_log, "bold"), (ax_lin, "normal")):
            bars = ax.bar(x + offset, vals, width, label=label, color=color)
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.1f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    fontweight=weight,
                )

    ax_log.set_yscale("log")
    ax_log.set_title("Latency Comparison (Log Scale - Lower is Better)")
    ax_log.set_ylabel("Latency (ms, log scale)")
    ax_lin.set_title("Latency Comparison (Linear Scale)")
    ax_lin.set_ylabel("Latency (ms)")

    for ax in (ax_log, ax_lin):
        ax.set_xticks(x)
        ax.set_xticklabels(layers, rotation=12, ha="right")
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend()

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    log.info("saved benchmark chart to %s", output_path)


def save_and_print_report(
    res_df: pd.DataFrame,
    samples: dict[str, Any],
    target_climate: str,
    target_month: int,
    total_rows: int,
    csv_path: str,
) -> None:
    display_df = res_df.drop(columns=["OLAP Scan Raw (ms)"])
    display_df.to_csv(csv_path, index=False)

    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS (MEDIAN OVER MULTIPLE RUNS)")
    print("=" * 80)
    print(display_df.to_string(index=False))

    print("\n" + "=" * 80)
    print("SAMPLE QUERY OUTPUTS (EVIDENCE OF REAL DATA EXECUTION)")
    print("=" * 80)

    print("\n[1] Operational Point-Lookup Result (Top 3 Scenes for BPBD Dashboard)")
    print(f"    Target Filter: climate='{target_climate}', month={target_month}")
    lookup_sample = samples.get("lookup_sample")
    if lookup_sample is not None and not lookup_sample.empty:
        cols = [c for c in ["scene_id", "climate", "month", "landcover", "center_lat", "center_lon"] if c in lookup_sample.columns]
        print(lookup_sample[cols].to_string(index=False))

    print(f"\n[2] Analytical OLAP Multi-Batch Scan Result (Grouped Across {total_rows:,} Rows)")
    print("    Aggregation: COUNT and MEAN(s1_s2_gap_hours) by climate & landcover")
    olap_sample = samples.get("olap_sample")
    if olap_sample is not None and not olap_sample.empty:
        print(olap_sample.reset_index().to_string(index=False))
    print("=" * 80 + "\n")