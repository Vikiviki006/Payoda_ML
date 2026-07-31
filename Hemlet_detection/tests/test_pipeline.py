"""Automated integration tests for validating configuration and utilities."""

import pytest
from pathlib import Path
import torch

from config import CLASS_NAMES, CLASS_MAPPING, DATA_YAML_PATH
from utils.helpers import load_yaml, check_gpu_environment
from utils.metrics import compute_f1_score


def test_class_mappings():
    """Validates dataset class mappings consistency."""
    assert len(CLASS_NAMES) == 3
    assert CLASS_MAPPING["helmet"] == 0
    assert CLASS_MAPPING["head"] == 1
    assert CLASS_MAPPING["person"] == 2


def test_f1_score_calculation():
    """Validates mathematical metric F1 calculation function."""
    f1 = compute_f1_score(0.8, 0.8)
    assert pytest.approx(f1, 0.01) == 0.8

    zero_f1 = compute_f1_score(0.0, 0.0)
    assert zero_f1 == 0.0


def test_yaml_loading():
    """Tests loading configuration files."""
    if DATA_YAML_PATH.exists():
        data = load_yaml(DATA_YAML_PATH)
        assert "names" in data
        assert "train" in data


def test_device_check():
    """Validates GPU detection string return type."""
    device = check_gpu_environment()
    assert device in ["0", "cpu"]