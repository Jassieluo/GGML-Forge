"""Validate and apply Forge's stable-diffusion.cpp integration patch set."""

from __future__ import annotations

from pathlib import Path


PATCH_REVISION = 0


class PatchConflict(RuntimeError):
    pass


def apply(upstream: Path) -> None:
    """Apply source patches in place. Revision zero currently needs no edits."""
    verify(upstream)


def verify(upstream: Path) -> None:
    cmake = upstream / "CMakeLists.txt"
    if not cmake.is_file():
        raise PatchConflict(f"missing stable-diffusion.cpp CMakeLists.txt: {cmake}")
    text = cmake.read_text(encoding="utf-8")
    ggml_cmake = upstream / "cmake" / "ggml.cmake"
    if not ggml_cmake.is_file():
        raise PatchConflict(f"missing stable-diffusion.cpp cmake/ggml.cmake: {ggml_cmake}")
    ggml_text = ggml_cmake.read_text(encoding="utf-8")

    missing = []
    if "set(SD_LIB stable-diffusion)" not in text:
        missing.append("set(SD_LIB stable-diffusion)")
    if "SD_USE_UPSTREAM_GGML" not in text or "SD_USE_UPSTREAM_GGML" not in ggml_text:
        missing.append("SD_USE_UPSTREAM_GGML")
    for contract in ("if(NOT TARGET ggml", "add_subdirectory("):
        if contract not in ggml_text:
            missing.append(contract)
    if missing:
        raise PatchConflict(
            "stable-diffusion.cpp no longer supports the Forge parent-GGML bridge: "
            + ", ".join(missing)
        )

    private_headers = ("src/ggml-impl.h",)
    missing_headers = [path for path in private_headers if not (upstream / "ggml" / path).is_file()]
    # An uninitialized bundled GGML is intentional. Validate its tree entry in
    # the updater; only validate headers when the nested submodule is present.
    if (upstream / "ggml" / ".git").exists() and missing_headers:
        raise PatchConflict(
            "stable-diffusion.cpp bundled GGML private-header contract changed: "
            + ", ".join(missing_headers)
        )
