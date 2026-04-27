from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import joblib


def ensure_directory(path: Path | str) -> Path:
    """Create a directory path if it does not exist."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_model_artifact(artifact: Dict[str, Any], output_path: Path | str) -> None:
    """Persist model artifacts using joblib."""
    output_file = Path(output_path)
    ensure_directory(output_file.parent)
    joblib.dump(artifact, output_file)


def load_model_artifact(model_path: Path | str) -> Dict[str, Any]:
    """Load a model artifact from disk."""
    return joblib.load(Path(model_path))


def write_metrics_section(
    metrics_path: Path | str,
    title: str,
    metrics: Dict[str, float],
    *,
    append: bool,
) -> None:
    """Write a named metric section to outputs/metrics.txt."""
    output_file = Path(metrics_path)
    ensure_directory(output_file.parent)

    lines = [title] + [f"{name}: {value:.4f}" for name, value in metrics.items()]
    section_text = "\n".join(lines) + "\n"

    if append and output_file.exists():
        prefix = "\n" if output_file.stat().st_size > 0 else ""
        with output_file.open("a", encoding="utf-8") as file_handle:
            file_handle.write(prefix + section_text)
        return

    output_file.write_text(section_text, encoding="utf-8")
