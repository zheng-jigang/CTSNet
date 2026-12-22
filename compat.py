"""Helpers shared by the analysis and table-building scripts.

The training code no longer needs this module; it only provides path setup,
deterministic seeding and a model factory handle for the scripts under the
repository root.
"""

import random
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent


def prepare():
    """Put the repository root and ``model/`` on ``sys.path`` (idempotent)."""
    for path in (ROOT, ROOT / "model"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def load_original_train():
    """Return the training module, which exposes ``build_model(name, n_cls)``."""
    prepare()
    import train

    return train


def set_seed(seed: int):
    """Seed Python, NumPy and PyTorch so a run is reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


if __name__ == "__main__":
    prepare()
    mod = load_original_train()
    print("training module:", mod.__file__)