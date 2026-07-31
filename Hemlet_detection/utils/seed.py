"""Reproducibility utilities for seed generation across environments."""

import os
import random
import numpy as np
import torch
from utils.logger import setup_logger

logger = setup_logger("SeedUtils")


def set_seed(seed: int = 42) -> None:
    """Sets random seeds for Python, NumPy, PyTorch, and environment variables.

    Args:
        seed: The integer seed value.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    logger.info(f"Global random seed set to: {seed}")