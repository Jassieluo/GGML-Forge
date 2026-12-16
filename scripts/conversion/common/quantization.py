"""Model-independent GGUF quantization policy and execution."""

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from gguf import GGMLQuantizationType


QUANTIZED_TARGETS = (
    "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0",
    "IQ4_NL", "IQ4_XS", "MXFP4",
)
SUPPORTED_TARGETS = frozenset({"F16", "BF16", "F32", "Q4_K_M", "Q5_K_M", *QUANTIZED_TARGETS})
POLICY_STORAGE_TYPES = frozenset({"F32", "F16", "BF16", *QUANTIZED_TARGETS})
BLOCK_SIZES = {
    "Q2_K": 256, "Q3_K": 256, "Q4_K": 256, "Q5_K": 256, "Q6_K": 256, "IQ4_XS": 256,
    "Q4_0": 32, "Q4_1": 32, "Q5_0": 32, "Q5_1": 32, "Q8_0": 32,
    "IQ4_NL": 32, "MXFP4": 32,
}
FLOAT_SOURCE_TYPES = frozenset(
    t for t in (
        getattr(GGMLQuantizationType, "F32", None),
        getattr(GGMLQuantizationType, "F16", None),
        getattr(GGMLQuantizationType, "BF16", None),
    )
    if t is not None
)


def resolve_ggml_qtypes() -> Dict[str, GGMLQuantizationType]:
    mapping: Dict[str, GGMLQuantizationType] = {}
    for name in (*QUANTIZED_TARGETS, "BF16", "F16", "F32"):
        value = getattr(GGMLQuantizationType, name, None)
        if value is not None:
            mapping[name] = value
    return mapping


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: Tuple[int, ...]
    role: str = "weight"
    sensitivity: str = "normal"
    allowed_types: Tuple[str, ...] = ("Q4_K", "Q4_0", "Q8_0", "F16", "F32")
    quant_shape: Optional[Tuple[int, ...]] = None
    transform: Optional[str] = None

    @property
    def row_shape(self) -> Tuple[int, ...]:
        return self.quant_shape or self.shape


class QuantizationPolicy:
    """Apply GGML block constraints to provider-declared tensor semantics."""

    def __init__(self, target_type: str, rules: Optional[List[Dict[str, object]]] = None, name: str = ""):
        if target_type not in SUPPORTED_TARGETS:
            raise ValueError(f"Unsupported quantization target: {target_type}")
        self.target_type = target_type
        self.rules = rules or []
        self.name = name

    @classmethod
    def from_file(cls, path: str, target_type: str) -> "QuantizationPolicy":
        with open(path, "r", encoding="utf-8") as handle:
            document = json.load(handle)
        if not isinstance(document, dict):
            raise ValueError("Quantization policy must be a JSON object")
        rules = document.get("rules", [])
        if not isinstance(rules, list):
            raise ValueError("Quantization policy 'rules' must be an array")
        for index, rule in enumerate(rules):
            if not isinstance(rule, dict) or not isinstance(rule.get("types"), list):
                raise ValueError(f"Quantization policy rule {index} must contain a 'types' array")
            for selector in ("role", "sensitivity"):
                if selector in rule and not isinstance(rule[selector], list):
                    raise ValueError(f"Quantization policy rule {index} '{selector}' must be an array")
            if "name" in rule and not isinstance(rule["name"], str):
                raise ValueError(f"Quantization policy rule {index} 'name' must be a regular expression string")
            if "name" in rule:
                re.compile(rule["name"])
            invalid = set(rule["types"]) - POLICY_STORAGE_TYPES
            if invalid:
                raise ValueError(f"Quantization policy rule {index} has unsupported types: {sorted(invalid)}")
        return cls(target_type, rules=rules, name=str(document.get("name", "")))

    @staticmethod
    def _row_compatible(storage_type: str, shape: Tuple[int, ...]) -> bool:
        if len(shape) < 2:
            return storage_type in ("F16", "BF16", "F32")
        block = BLOCK_SIZES.get(storage_type)
        return block is None or shape[0] % block == 0

    def candidates(self, spec: TensorSpec) -> Tuple[str, ...]:
        allowed = set(spec.allowed_types)
        if allowed == {"F32"}:
            return ("F32",)

        preferred = None
        for rule in self.rules:
            roles = rule.get("role")
            sensitivities = rule.get("sensitivity")
            name_pattern = rule.get("name")
            role_match = roles is None or spec.role in roles
            sensitivity_match = sensitivities is None or spec.sensitivity in sensitivities
            name_match = name_pattern is None or re.search(name_pattern, spec.name) is not None
            if role_match and sensitivity_match and name_match:
                preferred = tuple(rule["types"])
                break

        if preferred is None:
            if self.target_type == "F16":
                preferred = ("F16",)
            elif self.target_type == "F32":
                preferred = ("F32", "F16")
            elif self.target_type == "BF16":
                preferred = ("BF16", "F16", "F32")
            elif self.target_type == "Q8_0":
                preferred = ("Q8_0", "F16")
            elif self.target_type == "Q4_K_M":
                if spec.sensitivity == "high":
                    preferred = ("Q8_0", "F16")
                else:
                    preferred = ("Q4_K", "Q5_K", "Q8_0", "F16")
            elif self.target_type == "Q5_K_M":
                if spec.sensitivity == "high":
                    preferred = ("Q8_0", "F16")
                else:
                    preferred = ("Q5_K", "Q6_K", "Q8_0", "F16")
            else:
                preferred = ("Q8_0", "F16") if spec.sensitivity == "high" else \
                    tuple(dict.fromkeys((self.target_type, "Q8_0", "F16")))

        result = tuple(
            storage_type for storage_type in preferred
            if storage_type in allowed and self._row_compatible(storage_type, spec.row_shape)
        )
        if not result:
            raise ValueError(
                f"Tensor {spec.name} has no valid storage type for target {self.target_type}; "
                f"shape={list(spec.row_shape)}, allowed={list(spec.allowed_types)}"
            )
        return result


@dataclass
class QuantizationReport:
    counts: Dict[str, int] = field(default_factory=lambda: {
        storage_type: 0 for storage_type in (*QUANTIZED_TARGETS, "BF16", "F16", "F32")
    })
    transformed: Dict[str, List[str]] = field(default_factory=dict)

    def record_transform(self, tag: Optional[str], name: str) -> None:
        if tag:
            self.transformed.setdefault(tag, []).append(name)
