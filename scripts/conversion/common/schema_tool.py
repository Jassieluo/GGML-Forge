"""Invoke the C++ Module-tree schema generator."""

import os
from pathlib import Path
import subprocess
from typing import Iterable, Optional

from .model_schema import ModelSchema


def _find_binary(env_var: str, base_name: str) -> Optional[Path]:
    configured = os.environ.get(env_var)
    if configured:
        path = Path(configured)
        if path.is_file():
            return path
        raise FileNotFoundError(f"{env_var} does not exist: {path}")

    root = Path(__file__).resolve().parents[3]
    executable = f"{base_name}.exe" if os.name == "nt" else base_name
    preferred = root / "build-x64-windows-cuda-sycl-cpu-dl-release-f16" / "bin" / executable
    if preferred.is_file():
        return preferred
    candidates = sorted(root.glob(f"build-*/bin/{executable}"))
    return candidates[0] if candidates else None


def find_quantize_tool() -> Optional[Path]:
    return _find_binary("FORGE_QUANTIZE_TOOL", "forge-quantize")


def _find_schema_tool() -> Path:
    found = _find_binary("NN_MODEL_SCHEMA_TOOL", "nn-model-schema")
    if found is not None:
        return found
    raise FileNotFoundError(
        "nn-model-schema is not built; build the nn-model-schema CMake target first"
    )


def load_cpp_schema(architecture: str, topology: Iterable[object] = ()) -> ModelSchema:
    command = [str(_find_schema_tool()), architecture]
    command.extend(str(value) for value in topology)
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "nn-model-schema failed")
    return ModelSchema.from_json(result.stdout)
