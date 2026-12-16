import gc
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from conversion.common.exporter import export_model
from conversion.common.model_schema import ModelSchema, ParameterContract
from conversion.common.quantization import (
    QUANTIZED_TARGETS, QuantizationPolicy, TensorSpec, resolve_ggml_qtypes,
)
from conversion.common.schema import ModelDefinition, Parameter
from conversion.common.schema_tool import find_quantize_tool


class QuantizationPolicyTest(unittest.TestCase):
    def test_block_fallback_and_sensitivity(self):
        normal = TensorSpec("weight", (128, 4))
        sensitive = TensorSpec("embedding", (256, 4), sensitivity="high")
        odd = TensorSpec("odd", (127, 4))

        self.assertEqual(QuantizationPolicy("Q4_K").candidates(normal), ("Q8_0", "F16"))
        self.assertEqual(QuantizationPolicy("Q4_K").candidates(sensitive), ("Q8_0", "F16"))
        self.assertEqual(QuantizationPolicy("Q4_0").candidates(odd), ("F16",))

    def test_every_script_target_has_policy_and_qtype_resolution(self):
        qtypes = resolve_ggml_qtypes()
        self.assertIn("F16", qtypes)
        self.assertIn("F32", qtypes)
        for target in (*QUANTIZED_TARGETS, "Q4_K_M", "Q5_K_M", "BF16", "F32"):
            with self.subTest(target=target):
                expected = "Q4_K" if target == "Q4_K_M" else ("Q5_K" if target == "Q5_K_M" else target)
                spec = TensorSpec("weight", (256, 2), allowed_types=(expected, "Q8_0", "F16", "F32"))
                self.assertEqual(QuantizationPolicy(target).candidates(spec)[0], expected)

    def test_user_rule_still_obeys_allowed_types(self):
        policy = QuantizationPolicy("Q4_0", rules=[{
            "role": ["conv1d_weight"],
            "types": ["Q8_0", "F16"],
        }])
        spec = TensorSpec("conv", (32, 8), role="conv1d_weight", allowed_types=("F16",))
        self.assertEqual(policy.candidates(spec), ("F16",))

    def test_name_regex_selects_tensor_rule(self):
        policy = QuantizationPolicy("Q4_0", rules=[
            {"name": r"^decoder\.", "types": ["Q8_0", "F16"]},
        ])
        selected = TensorSpec("decoder.weight", (32, 32))
        default = TensorSpec("encoder.weight", (32, 32))
        self.assertEqual(policy.candidates(selected), ("Q8_0", "F16"))
        self.assertEqual(policy.candidates(default), ("Q4_0", "Q8_0", "F16"))


class QuantizationExecutionTest(unittest.TestCase):
    def test_native_export_q4km_q5km_q6k_and_f32_preservation(self):
        lin_spec = TensorSpec(
            "proj.weight", (256, 4),
            allowed_types=("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16", "F16", "F32"),
        )
        self.assertEqual(QuantizationPolicy("Q5_K_M").candidates(lin_spec)[0], "Q5_K")
        self.assertEqual(QuantizationPolicy("Q6_K").candidates(lin_spec)[0], "Q6_K")
        self.assertEqual(QuantizationPolicy("BF16").candidates(lin_spec)[0], "BF16")

        if find_quantize_tool() is None:
            self.skipTest("forge-quantize tool is not built")

        contracts = (
            ParameterContract("proj.weight", True, "linear_weight",
                              ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16", "F32"), "native"),
            ParameterContract("proj.bias", True, "bias", ("F32",), "native"),
            ParameterContract("conv.weight", True, "conv1d_weight",
                              ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "F16", "F32"), "channel_rows"),
        )
        schema = ModelSchema(contracts)
        definition = ModelDefinition("test_native", schema=schema)
        definition.parameters.append(
            Parameter("proj.weight", np.linspace(-1.0, 1.0, 4 * 256, dtype=np.float32).reshape(4, 256),
                      _contract=contracts[0])
        )
        definition.parameters.append(
            Parameter("proj.bias", np.zeros(4, dtype=np.float32), _contract=contracts[1])
        )
        definition.parameters.append(
            Parameter("conv.weight", np.linspace(-0.5, 0.5, 4 * 256 * 3, dtype=np.float32).reshape(4, 256, 3),
                      _contract=contracts[2])
        )

        with tempfile.TemporaryDirectory() as directory:
            for target, expected_q, expected_counts in (
                ("Q4_K_M", GGMLQuantizationType.Q4_K, {"Q4_K": 1, "Q6_K": 1, "F32": 1}),
                ("Q5_K_M", GGMLQuantizationType.Q5_K, {"Q5_K": 1, "Q6_K": 1, "F32": 1}),
                ("Q6_K", GGMLQuantizationType.Q6_K, {"Q6_K": 2, "F32": 1}),
            ):
                with self.subTest(target=target):
                    out_path = str(Path(directory) / f"native_{target}.gguf")
                    report = export_model(definition, out_path, target_type=target)
                    for qname, cnt in expected_counts.items():
                        self.assertEqual(report.counts[qname], cnt)
                    reader = GGUFReader(out_path)
                    types = {t.name: t.tensor_type for t in reader.tensors}
                    self.assertEqual(types["proj.weight"], expected_q)
                    self.assertEqual(types["conv.weight"], GGMLQuantizationType.Q6_K)
                    self.assertEqual(types["proj.bias"], GGMLQuantizationType.F32)
                    del reader
                    gc.collect()

    def test_failed_native_export_preserves_existing_output(self):
        if find_quantize_tool() is None:
            self.skipTest("forge-quantize tool is not built")

        contracts = (
            ParameterContract("bad.weight", True, "linear_weight", ("Q4_K",), "native"),
        )
        schema = ModelSchema(contracts)
        definition = ModelDefinition("test_fail", schema=schema)
        # Width 128 is incompatible with Q4_K block size 256, and allowed_types excludes fallback.
        definition.parameters.append(
            Parameter("bad.weight", np.ones((4, 128), dtype=np.float32), _contract=contracts[0])
        )

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output.gguf"
            output.write_bytes(b"existing-output")
            with self.assertRaises(RuntimeError):
                export_model(definition, str(output), target_type="Q4_K")
            self.assertEqual(output.read_bytes(), b"existing-output")


if __name__ == "__main__":
    unittest.main()
