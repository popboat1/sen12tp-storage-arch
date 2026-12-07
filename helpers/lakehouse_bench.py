import logging
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import s3fs
from deltalake import DeltaTable, write_deltalake

from dataset import aggregate_olap, measure_ms
from helpers.config import BenchConfig

log = logging.getLogger("bench")
BYTES_PER_MB = 1024 * 1024


def init_s3(cfg: BenchConfig) -> tuple[s3fs.S3FileSystem, dict[str, str]]:
    s3 = s3fs.S3FileSystem(
        key=cfg.s3_access_key,
        secret=cfg.s3_secret_key,
        client_kwargs={"endpoint_url": cfg.s3_endpoint},
    )
    try:
        if not s3.exists(cfg.s3_bucket):
            s3.mkdir(cfg.s3_bucket)
    except Exception as err:
        raise ConnectionError(f"failed to reach s3 endpoint at {cfg.s3_endpoint}") from err

    storage_options = {
        "AWS_ACCESS_KEY_ID": cfg.s3_access_key,
        "AWS_SECRET_ACCESS_KEY": cfg.s3_secret_key,
        "AWS_ENDPOINT_URL": cfg.s3_endpoint,
        "AWS_REGION": cfg.s3_region,
        "AWS_ALLOW_HTTP": "true",
        "AWS_S3_ALLOW_UNSAFE_RENAME": "true",
    }
    return s3, storage_options


def _reset_prefix(s3: s3fs.S3FileSystem, prefix: str) -> None:
    if s3.exists(prefix):
        s3.rm(prefix, recursive=True)


def _prefix_size_mb(s3: s3fs.S3FileSystem, prefix: str) -> float:
    s3.invalidate_cache()
    return sum(f.get("size", 0) for f in s3.find(prefix, detail=True).values()) / BYTES_PER_MB


def _lookup_filter(split_val: str, climate: str, month: int) -> ds.Expression:
    return (
        (ds.field("split") == split_val)
        & (ds.field("climate") == climate)
        & (ds.field("month") == month)
    )


def _write_parquet_batches(
    s3: s3fs.S3FileSystem,
    prefix: str,
    frame: pd.DataFrame,
    num_batches: int,
    compression: str,
) -> None:
    chunk_size = (len(frame) + num_batches - 1) // num_batches
    for idx, start in enumerate(range(0, len(frame), chunk_size)):
        table = pa.Table.from_pandas(frame.iloc[start : start + chunk_size], preserve_index=False)
        pq.write_table(table, f"{prefix}/batch_{idx:03d}.parquet", filesystem=s3, compression=compression)


def bench_delta_lake(
    df: pd.DataFrame,
    s3: s3fs.S3FileSystem,
    storage_options: dict[str, str],
    cfg: BenchConfig,
    target_climate: str,
    target_month: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prefix = f"{cfg.s3_bucket}/{cfg.delta_prefix}"
    delta_uri = f"s3://{prefix}"

    _reset_prefix(s3, prefix)
    write_deltalake(
        delta_uri,
        df,
        mode="overwrite",
        partition_by=cfg.partition_cols,
        storage_options=storage_options,
    )
    dt = DeltaTable(delta_uri, storage_options=storage_options)
    dt.optimize.z_order(cfg.z_order_cols)

    filt = _lookup_filter(cfg.lookup_split, target_climate, target_month)
    lookup_ms, lookup_res = measure_ms(
        lambda: dt.to_pyarrow_dataset().to_table(filter=filt).slice(0, cfg.lookup_limit).to_pandas(),
        runs=5, warmup=2, label="delta:lookup",
    )

    def run_olap() -> pd.DataFrame:
        return aggregate_olap(dt.to_pandas(columns=cfg.olap_cols), cfg.groupby_cols, cfg.metric_col)

    olap_ms, olap_res = measure_ms(run_olap, runs=5, warmup=2, label="delta:olap")

    predicate = f"split = '{cfg.update_target_split}' AND month = {cfg.update_target_month}"
    updates = {"split": f"'{cfg.update_new_split}'"}
    # single run avoids accumulating duplicate delta log versions
    update_ms, _ = measure_ms(
        lambda: dt.update(predicate=predicate, updates=updates),
        runs=1, warmup=0, label="delta:update",
    )

    size_mb = _prefix_size_mb(s3, prefix)
    rows_k = len(df) / 1000.0

    bench = {
        "Storage Layer": "MinIO + Delta Lake (Z-Ordered)",
        "Point-Lookup (ms)": round(lookup_ms, 2),
        "OLAP Scan Raw (ms)": round(olap_ms, 2),
        "OLAP Multi-Batch Scan (ms)": f"{olap_ms:.2f} ({rows_k:.1f}k rows)",
        "Metadata Update Latency (ms)": round(update_ms, 2),
        "Storage Size (MB)": round(size_mb, 2),
    }
    samples = {
        "lookup_sample": lookup_res.head(3) if lookup_res is not None else None,
        "olap_sample": olap_res.head(5) if olap_res is not None else None,
    }
    return bench, samples


def bench_raw_parquet(
    df: pd.DataFrame,
    s3: s3fs.S3FileSystem,
    cfg: BenchConfig,
    target_climate: str,
    target_month: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    prefix = f"{cfg.s3_bucket}/{cfg.raw_parquet_prefix}"

    _reset_prefix(s3, prefix)
    _write_parquet_batches(s3, prefix, df, cfg.num_batches, cfg.compression)

    filt = _lookup_filter(cfg.lookup_split, target_climate, target_month)
    lookup_ms, _ = measure_ms(
        lambda: ds.dataset(prefix, filesystem=s3, format="parquet")
        .to_table(filter=filt)
        .slice(0, cfg.lookup_limit)
        .to_pydict(),
        runs=5, warmup=2, label="parquet:lookup",
    )

    def run_olap() -> pd.DataFrame:
        p_df = ds.dataset(prefix, filesystem=s3, format="parquet").to_table(columns=cfg.olap_cols).to_pandas()
        return aggregate_olap(p_df, cfg.groupby_cols, cfg.metric_col)

    olap_ms, _ = measure_ms(run_olap, runs=3, warmup=1, label="parquet:olap")

    # raw parquet is immutable; updating a subset forces a full 40-file rewrite
    def run_update() -> None:
        full_df = ds.dataset(prefix, filesystem=s3, format="parquet").to_table().to_pandas()
        mask = (full_df["split"] == cfg.update_target_split) & (full_df["month"] == cfg.update_target_month)
        full_df.loc[mask, "split"] = cfg.update_new_split
        _write_parquet_batches(s3, prefix, full_df, cfg.num_batches, cfg.compression)

    update_ms, _ = measure_ms(run_update, runs=1, warmup=0, label="parquet:update")
    size_mb = _prefix_size_mb(s3, prefix)
    rows_k = len(df) / 1000.0

    bench = {
        "Storage Layer": "Baseline: Raw Multi-Batch Parquet",
        "Point-Lookup (ms)": round(lookup_ms, 2),
        "OLAP Scan Raw (ms)": round(olap_ms, 2),
        "OLAP Multi-Batch Scan (ms)": f"{olap_ms:.2f} ({rows_k:.1f}k rows)",
        "Metadata Update Latency (ms)": round(update_ms, 2),
        "Storage Size (MB)": round(size_mb, 2),
    }
    return bench, {}