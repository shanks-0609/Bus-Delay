"""
Configuration loader for the bus_delay package.

Author / Contributor: Shashank Solaiappan (S24CSEU2692)
Group: G025 | Problem: MP094
"""

from pathlib import Path

import yaml


def get_project_root() -> Path:
    """Return the absolute path to the project root directory."""
    return Path(__file__).resolve().parent.parent.parent


def load_params(config_path: str = "params.yaml") -> dict:
    """
    Safely load project parameters from a YAML file.

    Args:
        config_path: Path to params.yaml relative to project root or absolute.

    Returns:
        dict: Parsed configuration dictionary.
    """
    root = get_project_root()
    full_path = Path(config_path)
    if not full_path.is_absolute():
        full_path = root / config_path

    with open(full_path, "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)
    return params
