import gc
import json
import logging
import statistics
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from helpers.config import BenchConfig

log = logging.getLogger("bench")
MS_PER_HOUR = 3_600_000.0
COORD_PRECISION = 6
GAP_PRECISION = 2


def measure_ms(
    fn: Callable[[], Any],
    runs: int = 5,
    warmup: int = 2,
    label: str | None = None,
) -> tuple[float, Any]:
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

    median_ms = statistics.median(samples)
    if label:
        log.info("[%s] warmup=%d, runs=%d -> %.2f ms", label, warmup, runs, median_ms)
    return median_ms, last_res


def aggregate_olap(frame: pd.DataFrame, group_cols: list[str], metric_col: str) -> pd.DataFrame:
    return frame.groupby(group_cols).agg(
        cnt=(metric_col, "count"),
        avg_gap=(metric_col, "mean"),
    )


def load_and_scale_dataset(cfg: BenchConfig) -> pd.DataFrame:
    if not cfg.input_geojson.is_file():
        raise FileNotFoundError(f"dataset not found at {cfg.input_geojson.resolve()}")

    with cfg.input_geojson.open("r", encoding="utf-8") as f:
        features = json.load(f).get("features", [])
    if not features:
        raise ValueError(f"no geojson features found in {cfg.input_geojson}")

    base_rows = []
    for feat in features:
        props = feat.get("properties", {})
        coords = feat.get("geometry", {}).get("coordinates", [[[0.0, 0.0]]])[0]
        if not coords:
            continue

        pts = np.array(coords)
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
            "s1_s2_gap_hours": round(abs(s2_ts - s1_ts) / MS_PER_HOUR, GAP_PRECISION),
            "utm_epsg": str(props.get("utm_epsg", "EPSG:4326")),
            "month": int(props.get("month", 1)),
            "center_lat": round(float(np.mean(pts[:, 1])), COORD_PRECISION),
            "center_lon": round(float(np.mean(pts[:, 0])), COORD_PRECISION),
        })

    base_df = pd.DataFrame(base_rows)
    if cfg.scale_factor <= 1:
        return base_df

    n_base = len(base_df)
    np.random.seed(cfg.seed)
    repeated_df = pd.concat([base_df] * cfg.scale_factor, ignore_index=True)

    suffixes = np.repeat([f"_sim{rep:03d}" for rep in range(cfg.scale_factor)], n_base)
    repeated_df["scene_id"] = repeated_df["scene_id"].astype(str) + suffixes

    # jitter synthetic replicas so snappy doesn't cheat on identical rows
    mask = np.repeat([False] + [True] * (cfg.scale_factor - 1), n_base)
    if mask.any():
        n_masked = int(mask.sum())
        gap_lo, gap_hi = cfg.gap_hours_range
        repeated_df.loc[mask, "center_lat"] = (
            repeated_df.loc[mask, "center_lat"] + np.random.normal(0, cfg.coord_jitter_std, n_masked)
        ).round(COORD_PRECISION)
        repeated_df.loc[mask, "center_lon"] = (
            repeated_df.loc[mask, "center_lon"] + np.random.normal(0, cfg.coord_jitter_std, n_masked)
        ).round(COORD_PRECISION)
        repeated_df.loc[mask, "s1_s2_gap_hours"] = np.round(
            np.random.uniform(gap_lo, gap_hi, n_masked), GAP_PRECISION
        )

    log.info("prepared %s rows (%dx scale)", f"{len(repeated_df):,}", cfg.scale_factor)
    return repeated_df