"""The ONE place that says where TPU data lives (models, evaluation text, simulator builds). Nothing else in the TPU code may hard-code such a path.

    TPU_DATA_DIR      root (default $XDG_DATA_HOME/sparky/tpu, i.e. ~/.local/share/sparky/tpu; the platformdirs location contains a space on macOS, which `make` cannot handle)
    TPU_MODEL_DIR     Llama-architecture model directory (default $TPU_DATA_DIR/smollm2)
    TPU_WIKITEXT_DIR  directory with validation.txt and test.txt (default $TPU_DATA_DIR/wikitext2; fetch with tools/tpu_fetch_data.py)
    TPU_BUILD_DIR     Verilator build directories (default $TPU_DATA_DIR/build)
"""
from __future__ import annotations

import os
from pathlib import Path


def _path(var: str, default) -> Path:
    v = os.environ.get(var)
    return Path(v).expanduser() if v else default()


def data_dir() -> Path:
    return _path("TPU_DATA_DIR", lambda: Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "sparky" / "tpu")


def model_dir() -> Path:
    return _path("TPU_MODEL_DIR", lambda: data_dir() / "smollm2")


def build_dir(*parts: str) -> Path:
    return _path("TPU_BUILD_DIR", lambda: data_dir() / "build").joinpath(*parts)


def wikitext(split: str) -> Path:
    """Path of the `validation` or `test` text. A missing file is an error with the command that creates it, never a silent substitute."""
    f = _path("TPU_WIKITEXT_DIR", lambda: data_dir() / "wikitext2") / f"{split}.txt"
    if not f.is_file():
        raise FileNotFoundError(f"NOT RUN: {f} not found (run: python tools/tpu_fetch_data.py)")
    return f


def wikitext_text(split: str) -> str:
    return wikitext(split).read_text(encoding="utf-8")
