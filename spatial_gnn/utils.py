"""Shared utilities for the spatial GNN pipeline."""

import glob
import hashlib
import json
import logging
import os
import random
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import torch
import yaml

from constants import STATION_ORDER

log = logging.getLogger("spatial_gnn")

BASE_DIR = Path(__file__).resolve().parent


def get_base_dir() -> Path:
    return BASE_DIR


def resolve_path(path: str, base: Optional[Path] = None) -> Path:
    base = base or BASE_DIR
    p = Path(path)
    if p.is_absolute():
        return p
    return (base / p).resolve()


def load_config(config_path: str) -> Dict[str, Any]:
    path = resolve_path(config_path)
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config["_config_path"] = str(path)
    return config


def setup_logging(log_level: str, output_dir: str) -> None:
    level = getattr(logging, log_level.upper(), logging.INFO)
    log_dir = resolve_path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"spatial_gnn_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(level)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    root.addHandler(fh)
    root.addHandler(sh)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def config_hash(config: Dict[str, Any]) -> str:
    payload = {k: v for k, v in config.items() if not k.startswith("_")}
    blob = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def save_run_metadata(config: Dict[str, Any], args: Any) -> None:
    out_dir = resolve_path(config["output_dir"]) / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "timestamp": datetime.now().isoformat(),
        "random_seed": config.get("random_seed"),
        "config_hash": config_hash(config),
        "config_path": config.get("_config_path"),
        "args": vars(args),
    }
    with open(out_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def find_latest_cleaned_dir(results_dir: str) -> Optional[Path]:
    """Return path to the most recent run_YYYYMMDD_HHMMSS folder, or None."""
    base = resolve_path(results_dir)
    if not base.exists():
        return None
    pattern = re.compile(r"^run_\d{8}_\d{6}$")
    runs = sorted(
        [d for d in base.iterdir() if d.is_dir() and pattern.match(d.name)],
        key=lambda p: p.name,
    )
    return runs[-1] if runs else None


def _pivot_long_to_wide(df: pd.DataFrame) -> pd.DataFrame:
    if "element" in df.columns and "value" in df.columns:
        time_col = "time" if "time" in df.columns else df.columns[0]
        wide = df.pivot_table(index=time_col, columns="element", values="value", aggfunc="first")
        wide = wide.reset_index()
        wide.columns.name = None
        return wide
    return df


def _load_raw_station(data_dir: Path, station: str) -> Optional[pd.DataFrame]:
    station_dir = data_dir / station
    if not station_dir.exists():
        return None
    files = sorted(glob.glob(str(station_dir / "**" / "*.csv"), recursive=True))
    if not files:
        return None
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df = _pivot_long_to_wide(df)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.sort_values("time").drop_duplicates(subset=["time"], keep="first")
    return df.reset_index(drop=True)


def _load_cleaned_station(run_dir: Path, station: str) -> Optional[pd.DataFrame]:
    cleaned_path = run_dir / station / "cleaned" / "cleaned.csv"
    if not cleaned_path.exists():
        return None
    df = pd.read_csv(cleaned_path)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], errors="coerce")
        df = df.sort_values("time").drop_duplicates(subset=["time"], keep="first")
    return df.reset_index(drop=True)


def load_all_station_data(config: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    data_dir = resolve_path(config["data_dir"])
    results_dir = resolve_path(config["results_dir"])
    latest_run = find_latest_cleaned_dir(str(results_dir))

    station_dfs: Dict[str, pd.DataFrame] = {}
    for station in STATION_ORDER:
        df = None
        if latest_run is not None:
            df = _load_cleaned_station(latest_run, station)
            if df is not None:
                log.info("Loaded cleaned data for %s from %s", station, latest_run.name)
        if df is None:
            df = _load_raw_station(data_dir, station)
            if df is not None:
                log.warning("Using raw data fallback for %s", station)
        if df is not None:
            station_dfs[station] = df
        else:
            log.warning("No data found for station %s", station)
    return station_dfs


def run_stage(name: str, fn, *args, config: Optional[Dict[str, Any]] = None, **kwargs):
    """Run a pipeline stage with timing and error handling."""
    start = datetime.now()
    log.info("Stage '%s' started at %s", name, start.isoformat())
    try:
        result = fn(*args, **kwargs)
        elapsed = (datetime.now() - start).total_seconds()
        log.info("Stage '%s' completed in %.2f seconds", name, elapsed)
        return result
    except Exception as exc:
        elapsed = (datetime.now() - start).total_seconds()
        log.error("Stage '%s' failed after %.2f seconds: %s", name, elapsed, exc, exc_info=True)
        if config and config.get("strict_mode"):
            raise
        return None
