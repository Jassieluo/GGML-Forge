"""The only supported path from a canonical ModelDefinition to GGUF."""

import gc
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType

from .artifact import ArtifactBuilder
from .layout import write_layout_metadata, write_logical_shape_metadata
from .quantization import QuantizationPolicy, QuantizationReport, TensorSpec
from .schema import ModelDefinition, infer_role
from .schema_tool import find_quantize_tool
from .validation import ArtifactContract, validate_artifact


def _tensor_spec(parameter) -> TensorSpec:
    shape = tuple(reversed(parameter.data.shape))
    contract = parameter._contract
    if contract is None:
        role = infer_role(parameter.name, parameter.data).value
        return TensorSpec(
            parameter.name,
            shape,
            role=role,
            allowed_types=("F32",) if parameter.data.ndim <= 1 else ("F16", "F32"),
        )
    channel_rows = contract.quantized_layout == "channel_rows"
    flattened_rows = contract.quantized_layout in ("flattened_rows", "flexible_rows")
    return TensorSpec(
        parameter.name,
        shape,
        role=contract.usage,
        sensitivity="high" if contract.usage == "embedding_weight" else "normal",
        allowed_types=contract.direct_storage_types,
        quant_shape=(shape[1], shape[0], *shape[2:]) if channel_rows else
                    ((int(np.prod(shape[:-1])), shape[-1]) if flattened_rows else None),
        transform="channel_rows" if channel_rows else
                  ("flattened_rows" if flattened_rows else None),
    )


def _schema_to_json_dict(schema) -> dict:
    params = []
    for item in schema.parameters:
        entry = {
            "path": item.path,
            "required": item.required,
            "usage": item.usage,
            "direct_storage_types": list(item.direct_storage_types),
            "quantized_layout": item.quantized_layout,
        }
        if item.logical_shape is not None:
            entry["logical_shape"] = list(item.logical_shape)
        params.append(entry)
    return {"parameters": params}


def _export_via_native_quantize(
    definition: ModelDefinition,
    output_path: str,
    target_type: str,
    policy: QuantizationPolicy,
    quantize_tool: Path,
) -> QuantizationReport:
    if definition.schema is not None:
        definition.schema.validate_complete(parameter.name for parameter in definition.parameters)

    out_dir = Path(output_path).resolve().parent
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".forge-export-", dir=str(out_dir)) as tmp_dir:
        tmp_path = Path(tmp_dir)
        f32_path = tmp_path / "model.f32.gguf"
        schema_path = tmp_path / "schema.json"
        schema_path.write_text(json.dumps(_schema_to_json_dict(definition.schema)), encoding="utf-8")

        builder = ArtifactBuilder(str(f32_path), definition.architecture)
        layouts = {}
        logical_shapes = {}
        try:
            for name, entry in definition.metadata.items():
                method = "add_bool" if entry.kind == "bool" else f"add_{entry.kind}"
                getattr(builder, method)(name, entry.value)
            for parameter in definition.parameters:
                data = parameter.data.astype(np.float32, copy=False)
                if parameter.data.ndim > 4:
                    data = data.reshape(parameter.data.shape[0], -1)
                    logical_shapes[parameter.name] = tuple(reversed(parameter.data.shape))
                elif not parameter.layout.is_identity:
                    layouts[parameter.name] = parameter.layout
                elif parameter._contract is not None:
                    logical_shape = tuple(reversed(parameter.data.shape))
                    effective_rank = len(logical_shape)
                    while effective_rank > 1 and logical_shape[effective_rank - 1] == 1:
                        effective_rank -= 1
                    if effective_rank != len(logical_shape):
                        logical_shapes[parameter.name] = logical_shape
                builder.add_tensor(parameter.name, data, GGMLQuantizationType.F32)
            write_layout_metadata(builder, layouts)
            write_logical_shape_metadata(builder, logical_shapes)
            builder.write()
        except Exception:
            builder.abort()
            raise

        cmd = [
            str(quantize_tool),
            "--input", str(f32_path),
            "--output", str(output_path),
            "--type", target_type,
            "--schema", str(schema_path),
        ]
        if policy.rules:
            policy_path = tmp_path / "policy.json"
            policy_path.write_text(json.dumps({"name": policy.name, "rules": policy.rules}), encoding="utf-8")
            cmd.extend(["--policy", str(policy_path)])

        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
        if result.returncode != 0:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip() or "forge-quantize failed")
        if result.stdout.strip():
            print(result.stdout.strip())

    report = QuantizationReport()
    reader = GGUFReader(output_path)
    try:
        for tensor in reader.tensors:
            tname = tensor.tensor_type.name
            report.counts[tname] = report.counts.get(tname, 0) + 1
    finally:
        del reader
        gc.collect()

    validate_artifact(
        output_path,
        ArtifactContract.create(
            metadata=definition.metadata.keys(),
            tensors=(parameter.name for parameter in definition.parameters),
        ),
    )
    size = os.path.getsize(output_path) / (1024 ** 2)
    print(f"Exported {len(definition.parameters)} canonical parameters to {output_path} ({size:.1f} MB)")
    return report


def export_model(
    definition: ModelDefinition,
    output_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> QuantizationReport:
    if target_type != "F16" and definition.schema is None:
        raise ValueError("Quantized export requires a schema emitted by the C++ model")
    policy = policy or QuantizationPolicy(target_type)
    if policy.target_type != target_type:
        raise ValueError("Quantization policy target does not match requested target")

    if target_type != "F16":
        quantize_tool = find_quantize_tool()
        if quantize_tool is None:
            raise FileNotFoundError(
                "forge-quantize is not built; build the forge-quantize CMake target first"
            )
        return _export_via_native_quantize(
            definition, output_path, target_type, policy, quantize_tool
        )

    builder = ArtifactBuilder(output_path, definition.architecture)
    report = QuantizationReport()
    layouts = {}
    logical_shapes = {}
    try:
        for name, entry in definition.metadata.items():
            method = "add_bool" if entry.kind == "bool" else f"add_{entry.kind}"
            getattr(builder, method)(name, entry.value)

        for parameter in definition.parameters:
            spec = _tensor_spec(parameter)
            candidates = policy.candidates(spec)
            chosen = candidates[0]
            if chosen == "F32":
                data = parameter.data.astype(np.float32, copy=False)
                raw_type = GGMLQuantizationType.F32
            elif chosen == "F16":
                data = parameter.data.astype(np.float16, copy=False)
                raw_type = GGMLQuantizationType.F16
            else:
                raise RuntimeError(f"Unexpected non-float candidate in F16 export path: {chosen}")
            if spec.transform == "flattened_rows" and parameter.data.ndim > 4:
                data = data.reshape(parameter.data.shape[0], -1)
                logical_shapes[parameter.name] = tuple(reversed(parameter.data.shape))
            elif not parameter.layout.is_identity:
                layouts[parameter.name] = parameter.layout
            elif parameter._contract is not None:
                # GGML's runtime rank drops trailing singleton dimensions.
                # Preserve the schema rank for native tensors such as a
                # single-class Conv2d output [kw, kh, input, 1].
                logical_shape = tuple(reversed(parameter.data.shape))
                effective_rank = len(logical_shape)
                while effective_rank > 1 and logical_shape[effective_rank - 1] == 1:
                    effective_rank -= 1
                if effective_rank != len(logical_shape):
                    logical_shapes[parameter.name] = logical_shape
            builder.add_tensor(parameter.name, data, raw_type)
            report.counts[chosen] += 1

        if definition.schema is not None:
            definition.schema.validate_complete(parameter.name for parameter in definition.parameters)
        write_layout_metadata(builder, layouts)
        write_logical_shape_metadata(builder, logical_shapes)
        builder.write()
    except Exception:
        builder.abort()
        raise

    validate_artifact(
        output_path,
        ArtifactContract.create(
            metadata=definition.metadata.keys(),
            tensors=(parameter.name for parameter in definition.parameters),
        ),
    )
    size = os.path.getsize(output_path) / (1024 ** 2)
    print(f"Exported {len(definition.parameters)} canonical parameters to {output_path} ({size:.1f} MB)")
    return report
