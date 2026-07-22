"""Load source-backed reference curves for comparison plots."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np


REFERENCE_ROOT = Path(__file__).resolve().parent / "reference"


def load_reference_csv(path: Path) -> Dict[str, np.ndarray]:
    if not path.exists():
        raise FileNotFoundError(
            f"Reference data is missing: {path}. Regenerate it with "
            "`python extract_paper_figure1.py` or `python extract_official_gym_v2.py`."
        )
    data = np.genfromtxt(path, delimiter=",", names=True)
    data = np.atleast_1d(data)
    return {
        "steps": np.asarray(data["step"], dtype=np.int64),
        "mean": np.asarray(data["mean_return"], dtype=np.float64),
        "minimum": np.asarray(data["min_return"], dtype=np.float64),
        "maximum": np.asarray(data["max_return"], dtype=np.float64),
    }


def load_paper_vector_reference(env_name: str) -> Dict[str, np.ndarray]:
    return load_reference_csv(REFERENCE_ROOT / "paper_figure1_vector" / "data" / f"{env_name}.csv")


def load_official_gym_v2_reference(env_name: str) -> Dict[str, np.ndarray]:
    return load_reference_csv(REFERENCE_ROOT / "official_gym_v2" / "data" / f"{env_name}.csv")
