"""Scalar classifiers can reuse frozen thresholds without sharing tick state."""
from dataclasses import FrozenInstanceError, asdict, fields
import importlib.util
from pathlib import Path
import sys

import pytest


INVOLVEMENT = Path(__file__).resolve().parents[1] / "vendor/analysis/network_engine/involvement"


def load(name):
    spec = importlib.util.spec_from_file_location(f"scalar_defaults_{name}", INVOLVEMENT / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def activity():
    return load("barcodes")


@pytest.fixture
def condition():
    return load("conditions")


def forbidden_constructor(*args, **kwargs):
    raise AssertionError("Scalar calls must reuse the frozen module default")


@pytest.mark.parametrize("case,expected", [
    ((800.0, 80.0, 20.0, 40.0, 0.05, 0.0, 12000.0), "Rotary Drilling"),
    ((800.0, 30.0, 20.0, 40.0, 0.05, 0.0, 12000.0), "Circulating"),
    ((800.0, 80.0, 20.0, 40.0, 0.001, 0.0, 12000.0), "Reaming"),
    ((200.0, 80.0, 0.0, 40.0, 0.05, 0.0, 5001.0), "Connection Make/Break"),
    ((200.0, 80.0, 0.0, 40.0, 0.05, 0.0, 5000.0), "Tripping / Standby"),
])
def test_activity_reuses_one_default_with_unchanged_states_and_boundaries(activity, monkeypatch, case, expected):
    cached = activity._DEFAULT_ACTIVITY_DECODER_CONFIG
    fresh = activity.ActivityDecoderConfig()
    assert activity.decode_rig_activity_sample(*case, config=fresh) == expected
    monkeypatch.setattr(activity, "ActivityDecoderConfig", forbidden_constructor)
    for _ in range(3):
        assert activity.decode_rig_activity_sample(*case) == expected
        assert activity.decode_rig_activity_sample(*case, config=None) == expected
        assert activity._DEFAULT_ACTIVITY_DECODER_CONFIG is cached


@pytest.mark.parametrize("case,expected", [
    ((0.65, 0.50, 0.0, 1.0, 0.45, 8.0), "Nominal Coupled Equilibrium"),
    ((0.66, 0.9, 400.0, 2.0, 0.9, 9.0), "Hydraulic-Rotary Break"),
    ((0.1, 0.51, 0.0, 1.0, 0.9, 9.0), "Pack-Off Loading"),
    ((0.1, 0.1, 0.0, 1.0, 0.46, 8.1), "Stick-Slip Shock"),
])
def test_condition_reuses_one_default_with_unchanged_states_and_priority(condition, monkeypatch, case, expected):
    cached = condition._DEFAULT_CONDITION_CLASSIFIER_CONFIG
    fresh = condition.ConditionClassifierConfig()
    assert condition.classify_condition_state(*case, config=fresh) == expected
    monkeypatch.setattr(condition, "ConditionClassifierConfig", forbidden_constructor)
    for _ in range(3):
        assert condition.classify_condition_state(*case) == expected
        assert condition.classify_condition_state(*case, config=None) == expected
        assert condition._DEFAULT_CONDITION_CLASSIFIER_CONFIG is cached
    assert condition.classify_condition_state(*case, activity_state="Connection Make/Break") == condition.STATE_NOMINAL


def test_custom_activity_thresholds_do_not_leak_into_subsequent_default_ticks(activity, monkeypatch):
    cached = activity._DEFAULT_ACTIVITY_DECODER_CONFIG
    original = asdict(cached)
    custom = activity.ActivityDecoderConfig(flow_active_gpm=900.0)
    sample = (800.0, 80.0, 20.0, 40.0, 0.05, 0.0, 12000.0)
    monkeypatch.setattr(activity, "ActivityDecoderConfig", forbidden_constructor)
    for _ in range(3):
        assert activity.decode_rig_activity_sample(*sample, config=custom) == activity.STATE_TRIPPING
        assert activity.decode_rig_activity_sample(*sample) == activity.STATE_ROTARY_DRILLING
    assert asdict(cached) == original


def test_custom_condition_thresholds_do_not_leak_into_subsequent_default_ticks(condition, monkeypatch):
    cached = condition._DEFAULT_CONDITION_CLASSIFIER_CONFIG
    original = asdict(cached)
    red = condition.ConditionClassifierConfig(b08_mismatch_red_threshold=0.05)
    purple = condition.ConditionClassifierConfig(b02_mismatch_purple_threshold=0.05)
    sample = (0.1, 0.1, 0.0, 1.0, 0.1, 2.0)
    monkeypatch.setattr(condition, "ConditionClassifierConfig", forbidden_constructor)
    for _ in range(3):
        assert condition.classify_condition_state(*sample, config=red) == condition.STATE_HYDRAULIC_ROTARY_BREAK
        assert condition.classify_condition_state(*sample, config=purple) == condition.STATE_PACK_OFF
        assert condition.classify_condition_state(*sample) == condition.STATE_NOMINAL
    assert asdict(cached) == original


@pytest.mark.parametrize("name,attribute", [
    ("barcodes", "_DEFAULT_ACTIVITY_DECODER_CONFIG"),
    ("conditions", "_DEFAULT_CONDITION_CLASSIFIER_CONFIG"),
])
def test_shared_defaults_are_private_frozen_numeric_values(name, attribute):
    module = load(name)
    cached = getattr(module, attribute)
    assert attribute.startswith("_") and type(cached).__dataclass_params__.frozen
    for field in fields(cached):
        value = getattr(cached, field.name)
        assert isinstance(value, (float, int))
        with pytest.raises(FrozenInstanceError):
            setattr(cached, field.name, value + 1)
