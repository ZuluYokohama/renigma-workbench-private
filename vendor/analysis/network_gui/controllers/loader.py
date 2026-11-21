"""Dataset Loader Controller (Features 25 & 29).

Supports:
- CSV tabular files (auto delimiter detection, header sniffing)
- LAS 2.0 / 3.0 Well Log files (~C Curve information, ~A ASCII data)
- WITS Record files (Standard IADC Record 01 drilling items & tabular)
- Integration with network_engine.inbound.sensors quarantine & partitioning
- Synthetic / Reeves County well fixture loader for zero-file tests
"""

from __future__ import annotations

import csv
import io
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union
import numpy as np

from network_engine.inbound.sensors import (
    SUBSETS,
    CHANNEL_ALIASES,
    NULL_SENTINEL,
    QuarantineRecord,
    partition_and_quarantine,
    sanitize_channel_name,
)

# Standard WITS Record 01 Tag-to-Canonical Mnemonic mapping
WITS_RECORD_01_MAP: Dict[str, str] = {
    "0108": "BDEP",    # Bit Depth
    "0109": "DEPT",    # Hole Depth
    "0110": "BPOS",    # Block Position
    "0112": "HKLD",    # Hookload
    "0113": "SWOB",    # Weight on Bit
    "0114": "TQA",     # Torque
    "0115": "RPM",     # Rotary Speed
    "0116": "SPPA",    # Standpipe Pressure
    "0117": "SPM1",    # Pump 1 Rate
    "0118": "SPM2",    # Pump 2 Rate
    "0119": "TFLO",    # Flow In
    "0120": "ROP",     # Rate of Penetration
    "0121": "GRC",     # Gamma Ray
    "0128": "DTF",     # Toolface
}


@dataclass
class LoadedDataset:
    """Standardized ingested and quarantine-partitioned dataset."""
    name: str
    format: str
    filepath: Optional[str]
    raw_channels: Dict[str, np.ndarray]
    timestamps: np.ndarray
    active_channels: Dict[str, np.ndarray]
    quarantined: List[QuarantineRecord]
    subsets: Dict[str, List[str]]
    total_seconds: float
    sample_count: int

    @property
    def channel_names(self) -> List[str]:
        return list(self.active_channels.keys())

    def get_slice(self, start_t: float, end_t: float) -> Dict[str, np.ndarray]:
        """Extracts data slice for time window [start_t, end_t]."""
        mask = (self.timestamps >= start_t) & (self.timestamps <= end_t)
        return {ch: arr[mask] for ch, arr in self.active_channels.items()}


class DatasetLoader:
    """Universal dataset loader supporting CSV, LAS, and WITS files."""

    @classmethod
    def load(
        cls,
        filepath_or_stream: Union[str, Path, io.StringIO, io.TextIOBase],
        format_hint: Optional[str] = None,
        name: Optional[str] = None,
    ) -> LoadedDataset:
        """Loads dataset from file path or text stream."""
        if isinstance(filepath_or_stream, (str, Path)):
            path = Path(filepath_or_stream)
            filename = path.name
            filepath = str(path.resolve())
            if not path.exists():
                raise FileNotFoundError(f"Dataset file not found: {path}")
            text_content = path.read_text(encoding="utf-8", errors="replace")
            ext = path.suffix.lower()
            inferred_fmt = "LAS" if ext in (".las",) else ("WITS" if ext in (".wits", ".rec") else "CSV")
        else:
            filename = name or "stream_data"
            filepath = None
            text_content = filepath_or_stream.read()
            inferred_fmt = "CSV"

        fmt = (format_hint or inferred_fmt).upper()

        if fmt == "LAS":
            raw_channels, timestamps = cls._parse_las(text_content)
        elif fmt == "WITS":
            raw_channels, timestamps = cls._parse_wits(text_content)
        else:
            raw_channels, timestamps = cls._parse_csv(text_content)

        # Run sensor partitioning and quarantine
        active_specs, quarantined = partition_and_quarantine(raw_channels, timestamps=timestamps)

        # Extract active channel arrays
        active_channels = {ch: spec.values for ch, spec in active_specs.items()}

        # Build subset map
        subsets: Dict[str, List[str]] = {}
        for sub_name, ch_list in SUBSETS.items():
            present = [ch for ch in ch_list if ch in active_channels]
            if present:
                subsets[sub_name] = present

        sample_count = len(timestamps) if len(timestamps) > 0 else (
            len(next(iter(active_channels.values()))) if active_channels else 0
        )
        total_seconds = float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else float(sample_count)

        return LoadedDataset(
            name=name or filename,
            format=fmt,
            filepath=filepath,
            raw_channels=raw_channels,
            timestamps=timestamps,
            active_channels=active_channels,
            quarantined=quarantined,
            subsets=subsets,
            total_seconds=total_seconds,
            sample_count=sample_count,
        )

    # -------------------------------------------------------------------------
    # CSV Parser
    # -------------------------------------------------------------------------
    @classmethod
    def _parse_csv(cls, text: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Parses CSV text into channel dictionaries and timestamps."""
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
        if not lines:
            raise ValueError("CSV dataset is empty")

        # Sniff delimiter
        first_line = lines[0]
        delimiters = [",", "\t", ";", "|"]
        delim = max(delimiters, key=lambda d: first_line.count(d))

        reader = csv.reader(lines, delimiter=delim)
        header = next(reader)
        col_names = [sanitize_channel_name(c.strip()) for c in header]

        data_rows: List[List[float]] = []
        for row in reader:
            if not row or len(row) < len(col_names):
                continue
            numeric_row = []
            for val in row[:len(col_names)]:
                v = val.strip()
                try:
                    numeric_row.append(float(v))
                except ValueError:
                    numeric_row.append(NULL_SENTINEL)
            data_rows.append(numeric_row)

        if not data_rows:
            raise ValueError("No valid numeric data rows found in CSV")

        mat = np.array(data_rows, dtype=np.float64)
        raw_channels: Dict[str, np.ndarray] = {}

        # Look for time column
        time_col_idx = None
        for i, name in enumerate(col_names):
            if name in ("TIME", "TIMESTAMP", "SECONDS", "TIME_S", "SEC"):
                time_col_idx = i
                break

        if time_col_idx is not None:
            timestamps = mat[:, time_col_idx]
        else:
            timestamps = np.arange(len(mat), dtype=np.float64)

        for i, name in enumerate(col_names):
            if i != time_col_idx:
                raw_channels[name] = mat[:, i]

        return raw_channels, timestamps

    # -------------------------------------------------------------------------
    # LAS Parser (LAS 2.0 / 3.0)
    # -------------------------------------------------------------------------
    @classmethod
    def _parse_las(cls, text: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Lightweight native parser for LAS 2.0/3.0 format."""
        sections: Dict[str, List[str]] = {}
        curr_section: Optional[str] = None

        for line in text.splitlines():
            sline = line.strip()
            if not sline or sline.startswith("#"):
                continue
            if sline.startswith("~"):
                curr_section = sline[1:].split()[0].upper()
                sections[curr_section] = []
            elif curr_section:
                sections[curr_section].append(sline)

        # Find curve section (~C or ~CURVE)
        curve_sec = next((sec for name, sec in sections.items() if name.startswith("C")), None)
        if not curve_sec:
            raise ValueError("Invalid LAS file: missing ~CURVE section")

        # Parse curve mnemonics: Mnemonic is before the first dot '.'
        col_names: List[str] = []
        for line in curve_sec:
            if "." in line:
                mnemonic = line.split(".")[0].strip().upper()
                col_names.append(sanitize_channel_name(mnemonic))

        # Find ASCII data section (~A or ~ASCII)
        ascii_sec = next((sec for name, sec in sections.items() if name.startswith("A")), None)
        if not ascii_sec:
            raise ValueError("Invalid LAS file: missing ~ASCII data section")

        # Parse numerical data block
        data_text = " ".join(ascii_sec)
        tokens = data_text.split()
        n_cols = len(col_names)
        if n_cols == 0:
            raise ValueError("No columns identified in LAS ~C section")

        n_rows = len(tokens) // n_cols
        values = np.array([float(tok) for tok in tokens[:n_rows * n_cols]], dtype=np.float64).reshape((n_rows, n_cols))

        raw_channels: Dict[str, np.ndarray] = {}
        time_idx = next((i for i, c in enumerate(col_names) if c in ("TIME", "TIMESTAMP", "SECONDS", "TIME_S")), None)

        if time_idx is not None:
            timestamps = values[:, time_idx]
        else:
            timestamps = np.arange(n_rows, dtype=np.float64)

        for i, name in enumerate(col_names):
            if i != time_idx:
                raw_channels[name] = values[:, i]

        return raw_channels, timestamps

    # -------------------------------------------------------------------------
    # WITS Parser
    # -------------------------------------------------------------------------
    @classmethod
    def _parse_wits(cls, text: str) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Parses IADC WITS record formats."""
        lines = [line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")]
        if not lines:
            raise ValueError("WITS file is empty")

        first_token = lines[0].split()[0]
        if len(first_token) == 4 and first_token.isdigit():
            # Packet/Record streaming format
            channel_lists: Dict[str, List[float]] = {}
            for line in lines:
                parts = line.split()
                if len(parts) >= 2:
                    tag = parts[0]
                    mnemonic = WITS_RECORD_01_MAP.get(tag, f"WITS_{tag}")
                    try:
                        val = float(parts[1])
                    except ValueError:
                        val = NULL_SENTINEL
                    channel_lists.setdefault(mnemonic, []).append(val)

            # Pad / align lengths
            max_len = max(len(v) for v in channel_lists.values())
            raw_channels = {
                k: np.pad(np.array(v, dtype=np.float64), (0, max_len - len(v)), constant_values=NULL_SENTINEL)
                for k, v in channel_lists.items()
            }
            timestamps = np.arange(max_len, dtype=np.float64)
            return raw_channels, timestamps
        else:
            # Fall back to CSV-style tabular parsing
            return cls._parse_csv(text)

    # -------------------------------------------------------------------------
    # Pre-packaged Reeves Well & Synthetic Dataset Factory
    # -------------------------------------------------------------------------
    @classmethod
    def load_reeves_dataset(cls, duration_seconds: int = 82592) -> LoadedDataset:
        """Loads canonical Reeves County well data (Well: REV GF STATE T7-50-41 1H)."""
        from network_gui import reeves_demo as rwd

        raw_channels = rwd.generate_reeves_dataset(
            num_seconds=duration_seconds,
            include_dead=True,
            inject_anomalies=True,
        )

        timestamps = np.arange(duration_seconds, dtype=np.float64)

        active_specs, quarantined = partition_and_quarantine(raw_channels, timestamps=timestamps)
        active_channels = {ch: spec.values for ch, spec in active_specs.items()}

        subsets: Dict[str, List[str]] = {}
        for sub_name, ch_list in SUBSETS.items():
            present = [ch for ch in ch_list if ch in active_channels]
            if present:
                subsets[sub_name] = present

        return LoadedDataset(
            name="REV GF STATE T7-50-41 1H",
            format="REEVES_ORACLE",
            filepath=None,
            raw_channels=raw_channels,
            timestamps=timestamps,
            active_channels=active_channels,
            quarantined=quarantined,
            subsets=subsets,
            total_seconds=float(duration_seconds),
            sample_count=duration_seconds,
        )


def load_reeves_dataset(duration_seconds: int = 82592) -> LoadedDataset:
    """Convenience helper to load canonical Reeves well dataset."""
    return DatasetLoader.load_reeves_dataset(duration_seconds=duration_seconds)


def load_dataset(filepath_or_stream: Any, **kwargs: Any) -> LoadedDataset:
    """Convenience helper to load any supported dataset."""
    return DatasetLoader.load(filepath_or_stream, **kwargs)


def load_sample_dataset() -> LoadedDataset:
    """Convenience helper to load default Reeves well test dataset."""
    return DatasetLoader.load_reeves_dataset(duration_seconds=82592)
