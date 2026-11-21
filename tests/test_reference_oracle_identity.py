"""Exact identity in the independent oracle must not depend on BLAS rounding."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest


ORACLE = Path(__file__).resolve().parents[1] / "vendor/analysis/tests/fixtures/reference_oracle.py"
SPEC = importlib.util.spec_from_file_location("analysis_reference_oracle_identity", ORACLE)
ref = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ref)


def forbid_correlation(*args, **kwargs):
    raise AssertionError("Exact identity and degenerate inputs must not call corrcoef")


@pytest.mark.parametrize("scales", [[1], [1, 2, 4, 8], [128]])
@pytest.mark.parametrize("extra_sample", [[], [99.0]])
def test_exact_nonconstant_identity_has_unit_correlation_and_zero_gain(monkeypatch, scales, extra_sample):
    signal = np.array([0.0, 1.5, -2.0, 3.0, 0.5, -1.0, 2.5, 4.0])
    monkeypatch.setattr(ref.np, "corrcoef", forbid_correlation)
    same_prefix = np.concatenate([signal.copy(), extra_sample])
    assert ref.compute_scale_locked_coupling(signal, same_prefix, scales=scales) == (1.0, 1.0, 1, 0.0)


def test_adjacent_float_signals_still_use_general_multiscale_correlation(monkeypatch):
    signal = np.array([0.0, 1.5, -2.0, 3.0, 0.5, -1.0, 2.5, 4.0])
    adjacent = signal.copy()
    adjacent[1] = np.nextafter(adjacent[1], np.inf)
    assert not np.array_equal(signal, adjacent)
    correlations = iter([np.nextafter(1.0, 0.0), 1.0])
    calls = []

    def rounded_correlation(x, y):
        calls.append((x.copy(), y.copy()))
        value = next(correlations)
        return np.array([[1.0, value], [value, 1.0]])

    monkeypatch.setattr(ref.np, "corrcoef", rounded_correlation)
    result = ref.compute_scale_locked_coupling(signal, adjacent, scales=[1, 2])
    assert len(calls) == 2
    assert np.array_equal(calls[0][0], signal)
    assert np.array_equal(calls[0][1], adjacent)
    assert result == (np.nextafter(1.0, 0.0), 1.0, 2, 1.0 - np.nextafter(1.0, 0.0))


@pytest.mark.parametrize("x,y", [
    ([], []), ([], [1.0, 2.0]), ([4.0], [4.0]),
    ([2.0] * 8, [2.0] * 8), ([0.0] * 8, list(range(8))),
    (list(range(8)), [0.0] * 8),
    ([1.0, 1.0 + 1e-10] * 4, [1.0, 1.0 + 1e-10] * 4),
])
def test_empty_short_and_constant_inputs_keep_zero_convention(monkeypatch, x, y):
    monkeypatch.setattr(ref.np, "corrcoef", forbid_correlation)
    assert ref.compute_scale_locked_coupling(np.array(x), np.array(y)) == (0.0, 0.0, 1, 0.0)


@pytest.mark.parametrize("nonfinite", [np.inf, -np.inf, np.nan])
def test_nonfinite_self_pairs_cannot_take_the_finite_identity_shortcut(monkeypatch, nonfinite):
    signal = np.array([0.0, 1.5, nonfinite, 3.0])
    calls = []

    def undefined_correlation(x, y):
        calls.append((x, y))
        return np.full((2, 2), np.nan)

    monkeypatch.setattr(ref.np, "corrcoef", undefined_correlation)
    with np.errstate(invalid="ignore"):
        result = ref.compute_scale_locked_coupling(signal, signal.copy(), scales=[1])
    assert len(calls) == 1
    assert np.isnan(result[0]) and np.isnan(result[1])
