"""Helper functions for I/O operations, GPU validation, and parameter loading."""

import os
import yaml
import torch
from pathlib import Path
from utils.logger import setup_logger

logger = setup_logger("Helpers")


def load_yaml(file_path: str | Path) -> dict:
    """Loads a YAML configuration file safely.

    Args:
        file_path: Path to the YAML file.

    Returns:
        dict: Parsed YAML dictionary.

    Raises:
        FileNotFoundError: If the specified file does not exist.
    """
    path = Path(file_path)
    if not path.exists():
        logger.error(f"Configuration file not found: {path}")
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config


def check_gpu_environment() -> str:
    """Detects available hardware compute device (CUDA GPU vs CPU).

    Returns:
        str: PyTorch device designation ("0" for CUDA GPU 0 or "cpu").
    """
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        gpu_count = torch.cuda.device_count()
        logger.info(f"GPU Detected: {gpu_name} (Count: {gpu_count})")
        return "0"
    else:
        logger.warning("No GPU detected. Falling back to CPU compute.")
        return "cpu"