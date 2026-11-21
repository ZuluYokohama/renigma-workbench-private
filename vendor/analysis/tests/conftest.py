"""Pytest configuration and shared fixtures for E2E and verification tests."""

import pytest
import numpy as np
from typing import Dict, Any

from tests.fixtures import reeves_well_data as rwd
from tests.fixtures import reference_oracle as ref


@pytest.fixture(scope="session")
def full_reeves_dataset() -> Dict[str, np.ndarray]:
    """Generates the full Reeves County synthetic dataset (1,280 seconds) with anomalies."""
    return rwd.generate_reeves_dataset(num_seconds=1280, seed=42, include_dead=True, inject_anomalies=True)


@pytest.fixture(scope="session")
def clean_drilling_dataset() -> Dict[str, np.ndarray]:
    """Generates continuous on-bottom drilling time-series (1,280 seconds) without anomalies."""
    return rwd.generate_reeves_dataset(num_seconds=1280, seed=42, include_dead=False, inject_anomalies=False)


@pytest.fixture(scope="session")
def sample_reeves_dataset() -> Dict[str, np.ndarray]:
    """Generates a smaller Reeves County dataset (640 seconds) for fast tests."""
    return rwd.generate_reeves_dataset(num_seconds=640, seed=101, include_dead=True, inject_anomalies=True)


@pytest.fixture(scope="session")
def clean_active_dataset(sample_reeves_dataset) -> Dict[str, np.ndarray]:
    """Returns only the 22 active channels without dead/stuck channels."""
    active_data, _, _ = ref.quarantine_sensors(sample_reeves_dataset)
    return active_data


@pytest.fixture(scope="session")
def bead_chain_setup():
    """Returns the toy bead-chain sheaf model with native and scrambled paths."""
    return ref.build_toy_bead_chain_sheaf()


@pytest.fixture(scope="session")
def hmac_secret_key() -> bytes:
    """Deterministic HMAC key for cryptographic evidence tests."""
    return b"Rig-Analysis-Engine-Secret-Key-2026-SHA256"


@pytest.fixture
def synthetic_specs():
    """Deterministic 6-subsystem synthetic specs (N=180)."""
    from network_engine.synthetic import coupled_subsystems
    return coupled_subsystems(n=180, seed=20261110)


@pytest.fixture
def benchmark():
    """Full benchmark object with ground-truth topology."""
    from network_engine.synthetic import generate_benchmark
    return generate_benchmark(n=180, seed=20261110)


@pytest.fixture
def simple_ctx():
    """Standard context dictionary for operator execution."""
    train = np.ones(80, dtype=bool)
    return {
        "mask": train,
        "train": train,
        "seed": 20261110,
        "trace": {},
    }

