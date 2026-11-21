"""Regression checks for the Layered worker's vendored numerical source."""

import os
import subprocess
import sys
from pathlib import Path


VENDOR = Path(__file__).resolve().parents[1] / "vendor" / "layered" / "src"


def run_layered(tmp_path, source):
    env = dict(os.environ, PYTHONPATH=str(VENDOR), PYTHONNOUSERSITE="1")
    result = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", source],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_mode_hash_all_shipped_presets(tmp_path):
    run_layered(tmp_path, """
from network_engine.kernel.mode import Mode, PRESETS
modes = {name: Mode.preset(name) for name in PRESETS}
assert 'structural_involvement' in modes
assert len({mode.hash for mode in modes.values()}) == len(modes)
for name, mode in modes.items():
    assert Mode.from_dict(mode.to_dict()).hash == mode.hash
    assert Mode.from_dict({'preset': name}).hash == mode.hash
""")


def test_regime_detector_distinguishes_zero_and_missing_support(tmp_path):
    run_layered(tmp_path, """
import numpy as np
from network_engine.dynamics import regime_changes

time = np.arange(40, dtype=float)
for stable in (0.0, 0.1, 3.0):
    x = np.full(40, stable)
    assert regime_changes(x, time, 2)['changes'] == []
    x[[6, 19, 30]] = np.nan
    assert regime_changes(x, time, 2)['changes'] == []
x = np.asarray([0.0] * 20 + [4.0] * 20)
result = regime_changes(x, time, 2)
assert len(result['changes']) == 1
assert abs(result['changes'][0]['size']) > 0
x = np.full(40, np.nan)
assert regime_changes(x, time, 2)['changes'] == []
""")


def test_variance_network_respects_support_scale_and_window(tmp_path):
    run_layered(tmp_path, """
import numpy as np
from network_engine.multiscale import variance_scale_network

windows = [[0, 2], [1, 3], [2, 4]]
a = {'channel': 'a', 'scales_samples': [2, 4], 'validity_windows_rel_s': windows,
     'haar_variance': [[0, 2], [1, 4], [0, 8]]}
b = {'channel': 'b', 'scales_samples': [4, 8], 'validity_windows_rel_s': windows,
     'haar_variance': [[2, 7], [4, 6], [8, 5]]}
c = {'channel': 'c', 'scales_samples': [4], 'validity_windows_rel_s': [[1, 3], [2, 4], [3, 5]],
     'haar_variance': [[2], [4], [8]]}
d = {'channel': 'd', 'scales_samples': [2, 4], 'validity_windows_rel_s': [],
     'haar_variance': []}
out = variance_scale_network([a, b, c, d])
scale_a = next(e for e in out['edges'] if e['a'] == ('a', 2))
assert np.isnan(scale_a['slope_series'][0]) and np.isnan(scale_a['slope_series'][2])
assert scale_a['slope_mean'] == 2.0
cross = [e for e in out['edges'] if e['kind'] == 'cross']
assert len(cross) == 1 and cross[0]['a'] == ('a', 4) and cross[0]['b'] == ('b', 4)
assert abs(cross[0]['corr'] - 1.0) < 1e-14
""")
