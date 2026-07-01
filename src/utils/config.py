"""
utils/config.py

Configuration loader for the Clinical Differential Diagnosis pipeline.
Supports YAML configs with environment variable overrides.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from dataclasses import dataclass, field


def _deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursively merge two dictionaries, override wins on conflict."""
    result = dict(base)
    for key, val in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = _deep_merge(result[key], val)
        else:
            result[key] = val
    return result


class Config:
    """
    Hierarchical configuration object that supports dot-notation access.

    Example
    -------
    >>> cfg = Config.from_yaml("configs/pipeline_config.yaml")
    >>> print(cfg.pipeline.mode)      # "cot"
    >>> print(cfg.retrieval.top_k)    # 5
    """

    def __init__(self, data: Dict[str, Any]):
        self._data = data
        for key, value in data.items():
            if isinstance(value, dict):
                setattr(self, key, Config(value))
            else:
                setattr(self, key, value)

    @classmethod
    def from_yaml(cls, path: str, overrides: Optional[Dict] = None) -> "Config":
        """Load config from YAML file with optional overrides."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if overrides:
            data = _deep_merge(data, overrides)

        return cls(data)

    @classmethod
    def from_multiple_yaml(cls, *paths: str) -> "Config":
        """Load and merge multiple YAML configs (later files take priority)."""
        merged: Dict = {}
        for p in paths:
            with open(p, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            merged = _deep_merge(merged, data)
        return cls(merged)

    def get(self, key: str, default: Any = None) -> Any:
        """Safe get with default value."""
        return self._data.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        """Convert back to plain dictionary."""
        return self._data

    def __repr__(self) -> str:
        return f"Config({list(self._data.keys())})"


def load_pipeline_config(
    pipeline_cfg: str = "configs/pipeline_config.yaml",
    model_cfg: str = "configs/model_config.yaml",
    overrides: Optional[Dict] = None,
) -> Config:
    """
    Load and merge pipeline + model configs.

    Parameters
    ----------
    pipeline_cfg : str
        Path to pipeline_config.yaml
    model_cfg : str
        Path to model_config.yaml
    overrides : dict, optional
        Runtime overrides (e.g., from CLI arguments)

    Returns
    -------
    Config
        Merged configuration object
    """
    cfg = Config.from_multiple_yaml(pipeline_cfg, model_cfg)
    if overrides:
        cfg = Config(_deep_merge(cfg.to_dict(), overrides))
    return cfg
