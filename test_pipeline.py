import gc
import json
import logging
import os
import statistics
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import s3fs
from cassandra.cluster import (
    EXEC_PROFILE_DEFAULT,
    Cluster,
    ExecutionProfile,
    NoHostAvailable,
)
from cassandra.concurrent import execute_concurrent_with_args
from cassandra.policies import RoundRobinPolicy
from deltalake import DeltaTable, write_deltalake

warnings.filterwarnings("ignore", category=DeprecationWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("bench")

BYTES_PER_MB = 1024 * 1024


def load_config(path: str = "config.json") -> dict[str, Any]:
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"missing configuration file: {cfg_path.resolve()}")
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    cfg["storage"]["access_key"] = os.getenv("S3_ACCESS_KEY", cfg["storage"]["access_key"])
    cfg["storage"]["secret_key"] = os.getenv("S3_SECRET_KEY", cfg["storage"]["secret_key"])
    cfg["storage"]["endpoint_url"] = os.getenv("S3_ENDPOINT_URL", cfg["storage"]["endpoint_url"])
    return cfg


def measure_ms(fn: Callable[[], Any], runs: int = 5, warmup: int = 2) -> tuple[float, Any]:
    # warm up socket pools and os page cache before recording
    for _ in range(warmup):
        fn()

    samples = []
    last_res = None
    for _ in range(runs):
        gc.collect()
        gc.disable()
        try:
            t0 = time.perf_counter()
            last_res = fn()
            samples.append((time.perf_counter() - t0) * 1000.0)
        finally:
            gc.enable()

    return statistics.median(samples), last_res


def split_df(frame: pd.DataFrame, num_chunks: int) -> list[pd.DataFrame]:
    if num_chunks <= 0:
        raise ValueError(f"num_chunks must be positive, got {num_chunks}")
    chunk_size = (len(frame) + num_chunks - 1) // num_chunks
    return [frame.iloc[i : i + chunk_size] for i in range(0, len(frame), chunk_size)]


def aggregate_olap(frame: pd.DataFrame, group_cols: list[str], metric_col: str) -> pd.DataFrame:
    return frame.groupby(group_cols).agg(
        cnt=(metric_col, "count"),
        avg_gap=(metric_col, "mean"),
    )


def build_dataset_filter(split_val: str, climate: str, month: int) -> ds.Expression:
    return (
        (ds.field("split") == split_val)
        & (ds.field("climate") == climate)
        & (ds.field("month") == month)
    )


def reset_s3_prefix(s3: s3fs.S3FileSystem, prefix: str) -> None:
    if s3.exists(prefix):
        s3.rm(prefix, recursive=True)


def get_s3_size_mb(s3: s3fs.S3FileSystem, prefix: str) -> float:
    s3.invalidate_cache()
    files = s3.find(prefix, detail=True)
    return sum(f.get("size", 0) for f in files.values()) / BYTES_PER_MB


def write_parquet_batches(
    s3: s3fs.S3FileSystem,
    prefix: str,
    frame: pd.DataFrame,
    num_batches: int,
    compression: str,
) -> None:
    for idx, chunk in enumerate(split_df(frame, num_batches)):
        table = pa.Table.from_pandas(chunk, preserve_index=False)
        pq.write_table(
            table,
            f"{prefix}/batch_{idx:03d}.parquet",
            filesystem=s3,
            compression=compression,
        )


def load_and_scale_dataset(cfg: dict[str, Any]) -> pd.DataFrame:
    geojson_path = Path(cfg["paths"]["input_geojson"])
    if not geojson_path.is_file():
        raise FileNotFoundError(f"dataset not found at {geojson_path.resolve()}")

    with geojson_path.open("r", encoding="utf-8") as f:
        raw_geojson = json.load(f)

    features = raw_geojson.get("features", [])
    if not features:
        raise ValueError(f"no geojson features found in {geojson_path}")

    sim = cfg["simulation"]
    base_rows = []
    for feat in features:
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [[[0.0, 0.0]]])[0]
        if not coords:
            continue

        pts = np.array(coords)
        center_lon = round(float(np.mean(pts[:, 0])), sim["coord_precision"])
        center_lat = round(float(np.mean(pts[:, 1])), sim["coord_precision"])
        s1_ts = int(props.get("s1_timestamp_ms", 0))
        s2_ts = int(props.get("s2_timestamp_ms", 0))

        base_rows.append({
            "scene_id": str(props.get("scene_id", "")),
            "spatial_id": int(props.get("spatial_id", 0)),
            "split": str(props.get("split", "train")),
            "climate": str(props.get("climate", "Unknown")),
            "landcover": str(props.get("landcover", "Unknown")),
            "s1_timestamp_ms": s1_ts,
            "s2_timestamp_ms": s2_ts,
            "s1_s2_gap_hours": round(abs(s2_ts - s1_ts) / sim["ms_per_hour"], sim["gap_precision"]),
            "utm_epsg": str(props.get("utm_epsg", "EPSG:4326")),
            "month": int(props.get("month", 1)),
            "center_lat": center_lat,
            "center_lon": center_lon,
        })

    base_df = pd.DataFrame(base_rows)
    scale_factor = sim["scale_factor"]
    n_base = len(base_df)

    if scale_factor <= 1:
        return base_df

    # vectorized scaling avoids repeated dataframe allocations in a loop
    np.random.seed(sim["random_seed"])
    repeated_df = pd.concat([base_df] * scale_factor, ignore_index=True)

    suffixes = np.repeat([f"_sim{rep:03d}" for rep in range(scale_factor)], n_base)
    repeated_df["scene_id"] = repeated_df["scene_id"].astype(str) + suffixes

    # inject jitter on synthetic replicas so snappy compression doesn't cheat on identical rows
    mask = np.repeat([False] + [True] * (scale_factor - 1), n_base)
    if mask.any():
        total_masked = int(mask.sum())
        lat_noise = np.random.normal(0, sim["coord_jitter_std"], total_masked)
        lon_noise = np.random.normal(0, sim["coord_jitter_std"], total_masked)
        gap_vals = np.random.uniform(sim["gap_hours_min"], sim["gap_hours_max"], total_masked)

        repeated_df.loc[mask, "center_lat"] = (
            repeated_df.loc[mask, "center_lat"] + lat_noise
        ).round(sim["coord_precision"])
        repeated_df.loc[mask, "center_lon"] = (
            repeated_df.loc[mask, "center_lon"] + lon_noise
        ).round(sim["coord_precision"])
        repeated_df.loc[mask, "s1_s2_gap_hours"] = np.round(gap_vals, sim["gap_precision"])

    log.info("prepared %s rows (%dx scale)", f"{len(repeated_df):,}", scale_factor)
    return repeated_df


def connect_cassandra(c_cfg: dict[str, Any]) -> tuple[Cluster, Any]:
    retries = c_cfg.get("connect_retries", 15)
    delay = c_cfg.get("retry_delay_sec", 5)
    profile = ExecutionProfile(load_balancing_policy=RoundRobinPolicy())

    for attempt in range(1, retries + 1):
        # protocol_version=5 matches cassandra 4.1 and prevents protocol downgrade warnings
        cluster = Cluster(
            contact_points=c_cfg["hosts"],
            port=c_cfg["port"],
            protocol_version=5,
            execution_profiles={EXEC_PROFILE_DEFAULT: profile},
        )
        try:
            session = cluster.connect()
            return cluster, session
        except NoHostAvailable as err:
            cluster.shutdown()
            if attempt == retries:
                raise ConnectionError(
                    f"cannot connect to cassandra at {c_cfg['hosts']}:{c_cfg['port']} "
                    f"after {retries} attempts"
                ) from err
            log.info(
                "waiting for cassandra cql port %d (attempt %d/%d, retrying in %ds)...",
                c_cfg["port"], attempt, retries, delay,
            )
            time.sleep(delay)

    raise RuntimeError("unreachable cassandra connection state")


def bench_cassandra(
    df: pd.DataFrame,
    cfg: dict[str, Any],
    target_climate: str,
    target_month: int,
) -> dict[str, Any]:
    c_cfg = cfg["cassandra"]
    w_cfg = cfg["workload"]
    ks = c_cfg["keyspace"]
    fq_tbl = f"{ks}.{c_cfg['table']}"

    cluster, session = connect_cassandra(c_cfg)
    try:
        session.execute(
            f"CREATE KEYSPACE IF NOT EXISTS {ks} "
            f"WITH replication = {{'class': 'SimpleStrategy', 'replication_factor': '{c_cfg['replication_factor']}'}};"
        )
        # use fully qualified table name instead of session.set_keyspace to avoid server anti-pattern warning
        session.execute(f"DROP TABLE IF EXISTS {fq_tbl};")
        session.execute(f"""
            CREATE TABLE {fq_tbl} (
                scene_id text, spatial_id int, split text, climate text, landcover text,
                s1_timestamp_ms bigint, s2_timestamp_ms bigint, s1_s2_gap_hours double,
                utm_epsg text, month int, center_lat double, center_lon double,
                PRIMARY KEY ((climate), month, scene_id)
            );
        """)

        n_rows = c_cfg["sample_rows"]
        prepared = session.prepare(f"""
            INSERT INTO {fq_tbl} (
                scene_id, spatial_id, split, climate, landcover, s1_timestamp_ms,
                s2_timestamp_ms, s1_s2_gap_hours, utm_epsg, month, center_lat, center_lon
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """)
        rows_to_insert = list(df.head(n_rows).itertuples(index=False))
        execute_concurrent_with_args(
            session, prepared, rows_to_insert, concurrency=c_cfg["concurrency"]
        )

        lookup_q = (
            f"SELECT scene_id, landcover, center_lat, center_lon FROM {fq_tbl} "
            f"WHERE climate = %s AND month = %s LIMIT {w_cfg['lookup_limit']};"
        )
        lookup_ms, cass_lookup_res = measure_ms(
            lambda: list(session.execute(lookup_q, (target_climate, target_month))),
            runs=5,
            warmup=2,
        )

        target_scene = df["scene_id"].iloc[0]
        update_q = (
            f"UPDATE {fq_tbl} SET split = %s "
            f"WHERE climate = %s AND month = %s AND scene_id = %s;"
        )
        update_ms, _ = measure_ms(
            lambda: session.execute(
                update_q,
                (w_cfg["cassandra_verified_split"], target_climate, target_month, target_scene),
            ),
            runs=5,
            warmup=1,
        )

        cols_sql = ", ".join(w_cfg["olap_columns"])
        def run_cass_olap() -> pd.DataFrame:
            scan_df = pd.DataFrame(list(session.execute(f"SELECT {cols_sql} FROM {fq_tbl};")))
            return aggregate_olap(scan_df, w_cfg["groupby_columns"], w_cfg["metric_column"])

        olap_ms, cass_olap_res = measure_ms(run_cass_olap, runs=3, warmup=1)
        log.info(
            "cassandra -> lookup: %.2f ms | olap (%dk): %.2f ms | update: %.2f ms",
            lookup_ms, n_rows // 1000, olap_ms, update_ms,
        )

        bench_dict = {
            "Storage Layer": "Apache Cassandra (Operational AP)",
            "Point-Lookup (ms)": round(lookup_ms, 2),
            "OLAP Scan Raw (ms)": round(olap_ms, 2),
            "OLAP Multi-Batch Scan (ms)": f"{olap_ms:.2f} ({n_rows // 1000}k rows)",
            "Metadata Update Latency (ms)": round(update_ms, 2),
            "Storage Size (MB)": "N/A (SSTable)",
        }
        sample_dict = {
            "lookup_sample": pd.DataFrame([r._asdict() for r in cass_lookup_res[:3]]) if cass_lookup_res else None,
            "olap_sample": cass_olap_res.head(5) if cass_olap_res is not None else None,
        }
        return bench_dict, sample_dict
    finally:
        cluster.shutdown()


def init_s3(cfg: dict[str, Any]) -> tuple[s3fs.S3FileSystem, dict[str, str]]:
    s_cfg = cfg["storage"]
    s3 = s3fs.S3FileSystem(
        key=s_cfg["access_key"],
        secret=s_cfg["secret_key"],
        client_kwargs={"endpoint_url": s_cfg["endpoint_url"]},
    )
    try:
        if not s3.exists(s_cfg["bucket"]):
            s3.mkdir(s_cfg["bucket"])
    except Exception as err:
        raise ConnectionError(
            f"failed to reach s3 endpoint at {s_cfg['endpoint_url']}"
        ) from err

    storage_options = {
        "AWS_ACCESS_KEY_ID": s_cfg["access_key"],
        "AWS_SECRET_ACCESS_KEY": s_cfg["secret_key"],
        "AWS_ENDPOINT_URL": s_cfg["endpoint_url"],
        "AWS_REGION": s_cfg["region"],
        "AWS_ALLOW_HTTP": "true",
        "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
    }
    return s3, storage_options


def bench_delta_lake(
    df: pd.DataFrame,
    s3: s3fs.S3FileSystem,
    storage_options: dict[str, str],
    cfg: dict[str, Any],
    target_climate: str,
    target_month: int,
) -> dict[str, Any]:
    s_cfg = cfg["storage"]
    w_cfg = cfg["workload"]
    prefix = f"{s_cfg['bucket']}/{s_cfg['delta_prefix']}"
    delta_uri = f"s3://{prefix}"

    reset_s3_prefix(s3, prefix)
    write_deltalake(
        delta_uri,
        df,
        mode="overwrite",
        partition_by=s_cfg["partition_columns"],
        storage_options=storage_options,
    )
    dt = DeltaTable(delta_uri, storage_options=storage_options)
    dt.optimize.z_order(s_cfg["z_order_columns"])

    lookup_filter = build_dataset_filter(
        w_cfg["lookup_split"], target_climate, target_month
    )
    lookup_ms, delta_lookup_res = measure_ms(
        lambda: dt.to_pyarrow_dataset()
        .to_table(filter=lookup_filter)
        .slice(0, w_cfg["lookup_limit"])
        .to_pandas(),
        runs=5,
        warmup=2,
    )

    def run_delta_olap() -> pd.DataFrame:
        d_df = dt.to_pandas(columns=w_cfg["olap_columns"])
        return aggregate_olap(d_df, w_cfg["groupby_columns"], w_cfg["metric_column"])

    olap_ms, delta_olap_res = measure_ms(run_delta_olap, runs=5, warmup=2)

    predicate = f"split = '{w_cfg['update_target_split']}' AND month = {w_cfg['update_target_month']}"
    updates = {"split": f"'{w_cfg['update_new_split']}'"}
    # run state-mutating partition update once so delta log doesn't accumulate duplicate versions
    update_ms, _ = measure_ms(
        lambda: dt.update(predicate=predicate, updates=updates),
        runs=1,
        warmup=0,
    )

    size_mb = get_s3_size_mb(s3, prefix)
    rows_k = len(df) / 1000.0
    log.info(
        "delta lake -> lookup: %.2f ms | olap (%.1fk): %.2f ms | update: %.2f ms",
        lookup_ms, rows_k, olap_ms, update_ms,
    )

    bench_dict = {
        "Storage Layer": "MinIO + Delta Lake (Z-Ordered)",
        "Point-Lookup (ms)": round(lookup_ms, 2),
        "OLAP Scan Raw (ms)": round(olap_ms, 2),
        "OLAP Multi-Batch Scan (ms)": f"{olap_ms:.2f} ({rows_k:.1f}k rows)",
        "Metadata Update Latency (ms)": round(update_ms, 2),
        "Storage Size (MB)": round(size_mb, 2),
    }
    sample_dict = {
        "lookup_sample": delta_lookup_res.head(3) if delta_lookup_res is not None else None,
        "olap_sample": delta_olap_res.head(5) if delta_olap_res is not None else None,
    }
    return bench_dict, sample_dict


def bench_raw_parquet(
    df: pd.DataFrame,
    s3: s3fs.S3FileSystem,
    cfg: dict[str, Any],
    target_climate: str,
    target_month: int,
) -> dict[str, Any]:
    s_cfg = cfg["storage"]
    w_cfg = cfg["workload"]
    prefix = f"{s_cfg['bucket']}/{s_cfg['raw_parquet_prefix']}"
    num_batches = s_cfg["num_batches"]
    compression = s_cfg["parquet_compression"]

    reset_s3_prefix(s3, prefix)
    write_parquet_batches(s3, prefix, df, num_batches, compression)

    lookup_filter = build_dataset_filter(
        w_cfg["lookup_split"], target_climate, target_month
    )
    lookup_ms, _ = measure_ms(
        lambda: ds.dataset(prefix, filesystem=s3, format="parquet")
        .to_table(filter=lookup_filter)
        .slice(0, w_cfg["lookup_limit"])
        .to_pydict(),
        runs=5,
        warmup=2,
    )

    def run_pq_olap() -> pd.DataFrame:
        raw_ds = ds.dataset(prefix, filesystem=s3, format="parquet")
        p_df = raw_ds.to_table(columns=w_cfg["olap_columns"]).to_pandas()
        return aggregate_olap(p_df, w_cfg["groupby_columns"], w_cfg["metric_column"])

    olap_ms, _ = measure_ms(run_pq_olap, runs=3, warmup=1)

    # raw parquet is immutable; updating a subset requires a full read-modify-write cycle
    def run_pq_update() -> None:
        full_df = ds.dataset(prefix, filesystem=s3, format="parquet").to_table().to_pandas()
        mask = (full_df["split"] == w_cfg["update_target_split"]) & (
            full_df["month"] == w_cfg["update_target_month"]
        )
        full_df.loc[mask, "split"] = w_cfg["update_new_split"]
        write_parquet_batches(s3, prefix, full_df, num_batches, compression)

    update_ms, _ = measure_ms(run_pq_update, runs=1, warmup=0)
    size_mb = get_s3_size_mb(s3, prefix)
    rows_k = len(df) / 1000.0
    log.info(
        "raw parquet -> lookup: %.2f ms | olap (%.1fk): %.2f ms | update: %.2f ms",
        lookup_ms, rows_k, olap_ms, update_ms,
    )

    bench_dict = {
        "Storage Layer": "Baseline: Raw Multi-Batch Parquet",
        "Point-Lookup (ms)": round(lookup_ms, 2),
        "OLAP Scan Raw (ms)": round(olap_ms, 2),
        "OLAP Multi-Batch Scan (ms)": f"{olap_ms:.2f} ({rows_k:.1f}k rows)",
        "Metadata Update Latency (ms)": round(update_ms, 2),
        "Storage Size (MB)": round(size_mb, 2),
    }
    return bench_dict, {}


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

        # log scale on left panel prevents the ~2.7s parquet rewrite from squashing sub-20ms bars
        bars_log = ax_log.bar(x + offset, vals, width, label=col.replace(" Raw", ""), color=color)
        bars_lin = ax_lin.bar(x + offset, vals, width, label=col.replace(" Raw", ""), color=color)

        for bar in bars_log:
            h = bar.get_height()
            ax_log.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        for bar in bars_lin:
            h = bar.get_height()
            ax_lin.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax_log.set_yscale("log")
    ax_log.set_title("Latency Comparison (Log Scale - Lower is Better)")
    ax_log.set_ylabel("Latency (ms, log scale)")
    ax_log.set_xticks(x)
    ax_log.set_xticklabels(layers, rotation=12, ha="right")
    ax_log.grid(axis="y", linestyle="--", alpha=0.4)
    ax_log.legend()

    ax_lin.set_title("Latency Comparison (Linear Scale)")
    ax_lin.set_ylabel("Latency (ms)")
    ax_lin.set_xticks(x)
    ax_lin.set_xticklabels(layers, rotation=12, ha="right")
    ax_lin.grid(axis="y", linestyle="--", alpha=0.4)
    ax_lin.legend()

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    log.info("saved benchmark chart to %s", output_path)


def main() -> None:
    try:
        cfg = load_config()
        df = load_and_scale_dataset(cfg)
        target_climate = str(df["climate"].iloc[0])
        target_month = int(df["month"].iloc[0])

        s3, storage_options = init_s3(cfg)

        # run benchmarks sequentially to prevent s3/disk i/o contention from skewing latencies
        cass_res, cass_samples = bench_cassandra(df, cfg, target_climate, target_month)
        delta_res, delta_samples = bench_delta_lake(df, s3, storage_options, cfg, target_climate, target_month)
        pq_res, _ = bench_raw_parquet(df, s3, cfg, target_climate, target_month)

        results = [cass_res, delta_res, pq_res]
        res_df = pd.DataFrame(results)
        plot_benchmark_results(res_df, cfg["paths"]["output_chart"])

        display_df = res_df.drop(columns=["OLAP Scan Raw (ms)"])
        display_df.to_csv(cfg["paths"]["output_csv"], index=False)

        print("\n" + "=" * 80)
        print("BENCHMARK RESULTS (MEDIAN OVER MULTIPLE RUNS)")
        print("=" * 80)
        print(display_df.to_string(index=False))

        print("\n" + "=" * 80)
        print("SAMPLE QUERY OUTPUTS (EVIDENCE OF REAL DATA EXECUTION)")
        print("=" * 80)

        print(f"\n[1] Operational Point-Lookup Result (Top 3 Scenes for BPBD Dashboard)")
        print(f"    Target Filter: climate='{target_climate}', month={target_month}")
        lookup_sample = delta_samples.get("lookup_sample")
        if lookup_sample is not None and not lookup_sample.empty:
            disp_cols = [c for c in ["scene_id", "climate", "month", "landcover", "center_lat", "center_lon"] if c in lookup_sample.columns]
            print(lookup_sample[disp_cols].to_string(index=False))

        print(f"\n[2] Analytical OLAP Multi-Batch Scan Result (Grouped Across {len(df):,} Rows)")
        print(f"    Aggregation: COUNT and MEAN(s1_s2_gap_hours) by climate & landcover")
        olap_sample = delta_samples.get("olap_sample")
        if olap_sample is not None and not olap_sample.empty:
            print(olap_sample.reset_index().to_string(index=False))

        print("=" * 80 + "\n")
    except Exception as err:
        log.error("benchmark aborted: %s", err)
        sys.exit(1)


if __name__ == "__main__":
    main()