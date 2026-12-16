#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fish Speech S2-Pro Conversion & Quantization Script.

Supports:
  - --model-type dual_ar: converts S2-Pro (`fish_qwen3_omni` / `dual_ar`) from `config.json` +
    `model.safetensors` / `model.safetensors.index.json` + `tokenizer.json` to GGUF (`F16` or `Q4_K_M`).
  - --model-type dac: converts `codec.pth` (Modded DAC 44.1 kHz) to F16 GGUF, folding all
    weight_norm parametrizations (`parametrizations.weight.original0/1` and `weight_g/v`),
    computing Snake1d `beta = alpha + 1e-9`, and splitting fused `wqkv` projections.
"""

import argparse
import gc
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import torch
from safetensors import safe_open

_SCRIPT_DIR = Path(__file__).resolve().parent


def _find_repository_root(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if (candidate / "CMakeLists.txt").is_file() and (candidate / "scripts" / "conversion" / "common").is_dir():
            return candidate
    raise RuntimeError(f"cannot locate repository root from {path}")


_REPOSITORY_ROOT = _find_repository_root(_SCRIPT_DIR)
sys.path.insert(1, str(_REPOSITORY_ROOT / "gguf-py"))
sys.path.insert(1, str(_REPOSITORY_ROOT / "scripts"))

from conversion.common.exporter import _schema_to_json_dict
from conversion.common.model import ModelArtifact
from conversion.common.quantization import QuantizationPolicy, SUPPORTED_TARGETS
from conversion.common.schema_tool import find_quantize_tool, load_cpp_schema
from conversion.common.validation import ArtifactContract, validate_artifact


def _to_f32(t: torch.Tensor) -> np.ndarray:
    return t.detach().to(dtype=torch.float32, device="cpu").numpy()


def _to_compact_fp(t: torch.Tensor) -> np.ndarray:
    if t.ndim >= 2:
        return t.detach().to(dtype=torch.float16, device="cpu").numpy()
    return t.detach().to(dtype=torch.float32, device="cpu").numpy()


def _parse_s2_pro_config(src_dir: Path) -> dict:
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Expected config.json in {src_dir}")
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    if raw.get("model_type") == "fish_qwen3_omni":
        tc = raw["text_config"]
        adc = raw["audio_decoder_config"]
        n_head = int(tc["n_head"])
        head_dim = int(tc.get("head_dim") or (int(tc["dim"]) // n_head))
        fast_n_head = int(adc.get("n_head", n_head))
        fast_head_dim = int(adc.get("head_dim") or (int(adc["dim"]) // fast_n_head))
        return {
            "vocab_size": int(tc["vocab_size"]),
            "dim": int(tc["dim"]),
            "intermediate_size": int(tc["intermediate_size"]),
            "n_layer": int(tc["n_layer"]),
            "n_head": n_head,
            "n_kv_heads": int(tc.get("n_local_heads", n_head)),
            "head_dim": head_dim,
            "rope_base": float(tc.get("rope_base", 1000000.0)),
            "norm_eps": float(tc.get("norm_eps", 1e-6)),
            "max_seq_len": int(tc.get("max_seq_len", 32768)),
            "attention_qk_norm": bool(tc.get("attention_qk_norm", True)),
            "scale_codebook_embeddings": True,
            "norm_fastlayer_input": True,
            "semantic_begin_id": int(raw.get("semantic_start_token_id", 151678)),
            "semantic_end_id": int(raw.get("semantic_end_token_id", 155773)),
            "im_end_id": int(raw.get("eos_token_id", 151645)),
            "codebook_size": int(adc["vocab_size"]),
            "num_codebooks": int(adc["num_codebooks"]),
            "n_fast_layer": int(adc["n_layer"]),
            "fast_dim": int(adc.get("dim", tc["dim"])),
            "fast_intermediate_size": int(adc.get("intermediate_size", tc["intermediate_size"])),
            "fast_n_head": fast_n_head,
            "fast_n_kv_heads": int(adc.get("n_local_heads", fast_n_head)),
            "fast_head_dim": fast_head_dim,
            "fast_attention_qk_norm": bool(adc.get("attention_qk_norm", False)),
        }
    return raw


def _iter_safetensors_state(src_dir: Path):
    index_json = src_dir / "model.safetensors.index.json"
    single_st = src_dir / "model.safetensors"
    if index_json.is_file():
        index_data = json.loads(index_json.read_text(encoding="utf-8"))
        shards = sorted(set(index_data["weight_map"].values()))
        for shard in shards:
            with safe_open(str(src_dir / shard), framework="pt", device="cpu") as f:
                for k in sorted(f.keys()):
                    yield k, f.get_tensor(k)
    elif single_st.is_file():
        with safe_open(str(single_st), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                yield k, f.get_tensor(k)
    else:
        raise FileNotFoundError(f"No model.safetensors[.index.json] in {src_dir}")


def convert_dual_ar(
    src_dir: Path,
    dst_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> None:
    cfg = _parse_s2_pro_config(src_dir)
    schema = load_cpp_schema(
        "fish_speech_dual_ar",
        [cfg["n_layer"], cfg["n_fast_layer"], cfg["n_head"], cfg["n_kv_heads"]],
    )

    quantize_tool = None
    tmp_ctx = None
    stage_path = dst_path
    if target_type != "F16":
        quantize_tool = find_quantize_tool()
        if quantize_tool is None:
            raise FileNotFoundError("forge-quantize is not built; build forge-quantize first")
        out_dir = Path(dst_path).resolve().parent
        out_dir.mkdir(parents=True, exist_ok=True)
        tmp_ctx = tempfile.TemporaryDirectory(prefix=".fish-f16-", dir=str(out_dir))
        stage_path = str(Path(tmp_ctx.name) / "dual_ar_f16.gguf")

    try:
        artifact = ModelArtifact(
            stage_path,
            "fish_speech_dual_ar",
            schema=schema,
            target_type="F16",
            policy=None,
        )

        artifact.add_string("general.name", "FishSpeech-S2-Pro-DualAR")
        artifact.add_uint32("fish.lm.vocab_size", cfg["vocab_size"])
        artifact.add_uint32("fish.lm.dim", cfg["dim"])
        artifact.add_uint32("fish.lm.intermediate_size", cfg["intermediate_size"])
        artifact.add_uint32("fish.lm.n_layer", cfg["n_layer"])
        artifact.add_uint32("fish.lm.n_head", cfg["n_head"])
        artifact.add_uint32("fish.lm.n_kv_heads", cfg["n_kv_heads"])
        artifact.add_uint32("fish.lm.head_dim", cfg["head_dim"])
        artifact.add_float32("fish.lm.rope_base", cfg["rope_base"])
        artifact.add_float32("fish.lm.norm_eps", cfg["norm_eps"])
        artifact.add_uint32("fish.lm.max_seq_len", cfg["max_seq_len"])
        artifact.add_bool("fish.lm.attention_qk_norm", cfg["attention_qk_norm"])
        artifact.add_bool("fish.lm.scale_codebook_embeddings", cfg["scale_codebook_embeddings"])
        artifact.add_bool("fish.lm.norm_fastlayer_input", cfg["norm_fastlayer_input"])
        artifact.add_uint32("fish.lm.semantic_begin_id", cfg["semantic_begin_id"])
        artifact.add_uint32("fish.lm.semantic_end_id", cfg["semantic_end_id"])
        artifact.add_uint32("fish.lm.im_end_id", cfg["im_end_id"])
        artifact.add_uint32("fish.lm.codebook_size", cfg["codebook_size"])
        artifact.add_uint32("fish.lm.num_codebooks", cfg["num_codebooks"])
        artifact.add_uint32("fish.lm.n_fast_layer", cfg["n_fast_layer"])
        artifact.add_uint32("fish.lm.fast_dim", cfg["fast_dim"])
        artifact.add_uint32("fish.lm.fast_intermediate_size", cfg["fast_intermediate_size"])
        artifact.add_uint32("fish.lm.fast_n_head", cfg["fast_n_head"])
        artifact.add_uint32("fish.lm.fast_n_kv_heads", cfg["fast_n_kv_heads"])
        artifact.add_uint32("fish.lm.fast_head_dim", cfg["fast_head_dim"])
        artifact.add_bool("fish.lm.fast_attention_qk_norm", cfg["fast_attention_qk_norm"])

        q_size = cfg["n_head"] * cfg["head_dim"]
        kv_size = cfg["n_kv_heads"] * cfg["head_dim"]
        fq_size = cfg["fast_n_head"] * cfg["fast_head_dim"]
        fkv_size = cfg["fast_n_kv_heads"] * cfg["fast_head_dim"]

        exported_names = []
        for orig_k, t in _iter_safetensors_state(src_dir):
            if orig_k.startswith("text_model.model."):
                k = orig_k[len("text_model.model."):]
            elif orig_k.startswith("audio_decoder."):
                suf = orig_k[len("audio_decoder."):]
                if suf.startswith("codebook_embeddings."):
                    k = suf
                elif suf.startswith("embeddings."):
                    k = "fast_embeddings." + suf[len("embeddings."):]
                else:
                    k = "fast_" + suf
            else:
                k = orig_k

            if k.endswith(".attention.wqkv.weight"):
                prefix = k[:-len(".wqkv.weight")]
                is_fast = prefix.startswith("fast_layers.")
                qs = fq_size if is_fast else q_size
                kvs = fkv_size if is_fast else kv_size
                arr = _to_compact_fp(t)
                if arr.shape[0] != qs + 2 * kvs:
                    raise ValueError(f"Unexpected wqkv shape {arr.shape} for {k} (expected {qs + 2*kvs})")
                artifact.parameter(prefix + ".q_proj.weight", arr[:qs].copy())
                artifact.parameter(prefix + ".k_proj.weight", arr[qs:qs + kvs].copy())
                artifact.parameter(prefix + ".v_proj.weight", arr[qs + kvs:].copy())
                exported_names.extend([prefix + ".q_proj.weight", prefix + ".k_proj.weight", prefix + ".v_proj.weight"])
            else:
                artifact.parameter(k, _to_compact_fp(t))
                exported_names.append(k)

        meta_keys = list(artifact._definition.metadata.keys())
        print(f"Converting Fish Speech S2-Pro DualAR ({len(exported_names)} tensors, target={target_type}) -> {dst_path}")
        artifact.write()
        del artifact
        gc.collect()

        if quantize_tool is not None:
            tmp_dir = Path(tmp_ctx.name)
            schema_path = tmp_dir / "schema.json"
            schema_path.write_text(json.dumps(_schema_to_json_dict(schema)), encoding="utf-8")
            cmd = [
                str(quantize_tool),
                "--input", stage_path,
                "--output", dst_path,
                "--type", target_type,
                "--schema", str(schema_path),
            ]
            if policy and policy.rules:
                pol_path = tmp_dir / "policy.json"
                pol_path.write_text(json.dumps({"name": policy.name, "rules": policy.rules}), encoding="utf-8")
                cmd.extend(["--policy", str(pol_path)])
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            if res.returncode != 0:
                raise RuntimeError(res.stderr.strip() or res.stdout.strip() or "forge-quantize failed")
            if res.stdout.strip():
                print(res.stdout.strip())
            validate_artifact(dst_path, ArtifactContract.create(metadata=meta_keys, tensors=exported_names))

        print(f"Saved Fish Speech S2-Pro DualAR GGUF: {dst_path}")
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def _map_dac_key(name: str) -> Optional[str]:
    if name.endswith(".causal_mask") or name.endswith(".freqs_cis"):
        return None

    # Encoder
    m = re.match(r"^encoder\.block\.0\.(.+)$", name)
    if m:
        return f"encoder.conv_in.{m.group(1)}"

    m = re.match(r"^encoder\.block\.([1-4])\.block\.([0-2])\.block\.0\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) + 1, m.group(3)
        return f"encoder.blocks.{b}.res{r}.act1.{rest}"

    m = re.match(r"^encoder\.block\.([1-4])\.block\.([0-2])\.block\.1\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) + 1, m.group(3)
        return f"encoder.blocks.{b}.res{r}.conv1.{rest}"

    m = re.match(r"^encoder\.block\.([1-4])\.block\.([0-2])\.block\.2\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) + 1, m.group(3)
        return f"encoder.blocks.{b}.res{r}.act2.{rest}"

    m = re.match(r"^encoder\.block\.([1-4])\.block\.([0-2])\.block\.3\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) + 1, m.group(3)
        return f"encoder.blocks.{b}.res{r}.conv2.{rest}"

    m = re.match(r"^encoder\.block\.([1-4])\.block\.3\.(.+)$", name)
    if m:
        return f"encoder.blocks.{int(m.group(1)) - 1}.act.{m.group(2)}"

    m = re.match(r"^encoder\.block\.([1-4])\.block\.4\.(.+)$", name)
    if m:
        return f"encoder.blocks.{int(m.group(1)) - 1}.downconv.{m.group(2)}"

    m = re.match(r"^encoder\.block\.([1-4])\.block\.5\.(.+)$", name)
    if m:
        rest = m.group(2).replace(".attention_layer_scale.", ".attn_ls.").replace(".ffn_layer_scale.", ".ffn_ls.")
        return f"encoder.blocks.{int(m.group(1)) - 1}.tr.{rest}"

    m = re.match(r"^encoder\.block\.5\.(.+)$", name)
    if m:
        return f"encoder.act_out.{m.group(1)}"

    m = re.match(r"^encoder\.block\.6\.(.+)$", name)
    if m:
        return f"encoder.conv_out.{m.group(1)}"

    # Quantizer downsample/upsample
    m = re.match(r"^quantizer\.(downsample|upsample)\.(\d+)\.0\.(.+)$", name)
    if m:
        return f"quantizer.{m.group(1)}.{m.group(2)}.conv.{m.group(3)}"

    m = re.match(r"^quantizer\.(downsample|upsample)\.(\d+)\.1\.(.+)$", name)
    if m:
        return f"quantizer.{m.group(1)}.{m.group(2)}.block.{m.group(3)}"

    if name.startswith("quantizer."):
        return name.replace(".attention_layer_scale.", ".attn_ls.").replace(".ffn_layer_scale.", ".ffn_ls.")

    # Decoder
    m = re.match(r"^decoder\.model\.0\.(.+)$", name)
    if m:
        return f"decoder.conv_in.{m.group(1)}"

    m = re.match(r"^decoder\.model\.([1-4])\.block\.0\.(.+)$", name)
    if m:
        return f"decoder.blocks.{int(m.group(1)) - 1}.act.{m.group(2)}"

    m = re.match(r"^decoder\.model\.([1-4])\.block\.1\.(.+)$", name)
    if m:
        return f"decoder.blocks.{int(m.group(1)) - 1}.upconv.{m.group(2)}"

    m = re.match(r"^decoder\.model\.([1-4])\.block\.([2-4])\.block\.0\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) - 1, m.group(3)
        return f"decoder.blocks.{b}.res{r}.act1.{rest}"

    m = re.match(r"^decoder\.model\.([1-4])\.block\.([2-4])\.block\.1\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) - 1, m.group(3)
        return f"decoder.blocks.{b}.res{r}.conv1.{rest}"

    m = re.match(r"^decoder\.model\.([1-4])\.block\.([2-4])\.block\.2\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) - 1, m.group(3)
        return f"decoder.blocks.{b}.res{r}.act2.{rest}"

    m = re.match(r"^decoder\.model\.([1-4])\.block\.([2-4])\.block\.3\.(.+)$", name)
    if m:
        b, r, rest = int(m.group(1)) - 1, int(m.group(2)) - 1, m.group(3)
        return f"decoder.blocks.{b}.res{r}.conv2.{rest}"

    m = re.match(r"^decoder\.model\.5\.(.+)$", name)
    if m:
        return f"decoder.act_out.{m.group(1)}"

    m = re.match(r"^decoder\.model\.6\.(.+)$", name)
    if m:
        return f"decoder.conv_out.{m.group(1)}"

    raise ValueError(f"Unmapped DAC key: {name}")


def convert_dac(
    src_dir: Path,
    dst_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> None:
    ckpt_path = src_dir / "codec.pth" if src_dir.is_dir() else src_dir
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Expected codec.pth at {ckpt_path}")

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    if "state_dict" in raw:
        raw = raw["state_dict"]
    if any("generator." in k for k in raw):
        raw = {k.replace("generator.", ""): v for k, v in raw.items() if "generator." in k}

    # Fold both new parametrizations (original0/original1) and legacy weight_norm (weight_g/weight_v)
    fused: Dict[str, np.ndarray] = {}
    consumed = set()
    for k in sorted(raw.keys()):
        if k.endswith(".parametrizations.weight.original0"):
            prefix = k[:-len(".parametrizations.weight.original0")]
            v_key = prefix + ".parametrizations.weight.original1"
            g_t = raw[k].detach().to(torch.float32)
            v_t = raw[v_key].detach().to(torch.float32)
            fused[prefix + ".weight"] = torch._weight_norm(v_t, g_t, dim=0).cpu().numpy()
            consumed.add(k)
            consumed.add(v_key)
        elif k.endswith(".weight_g"):
            prefix = k[:-len(".weight_g")]
            v_key = prefix + ".weight_v"
            g_t = raw[k].detach().to(torch.float32)
            v_t = raw[v_key].detach().to(torch.float32)
            fused[prefix + ".weight"] = torch._weight_norm(v_t, g_t, dim=0).cpu().numpy()
            consumed.add(k)
            consumed.add(v_key)

    for k in sorted(raw.keys()):
        if k not in consumed:
            fused[k] = _to_f32(raw[k])

    schema = load_cpp_schema("fish_speech_dac")
    artifact = ModelArtifact(
        dst_path,
        "fish_speech_dac",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", "FishSpeech-S2-Pro-DAC")
    artifact.add_uint32("fish.dac.sample_rate", 44100)
    artifact.add_uint32("fish.dac.encoder_dim", 64)
    artifact.add_array("fish.dac.encoder_rates", [2, 4, 8, 8])
    artifact.add_uint32("fish.dac.latent_dim", 1024)
    artifact.add_uint32("fish.dac.decoder_dim", 1536)
    artifact.add_array("fish.dac.decoder_rates", [8, 8, 4, 2])
    artifact.add_array("fish.dac.encoder_transformer_layers", [0, 0, 0, 4])
    artifact.add_array("fish.dac.decoder_transformer_layers", [4, 0, 0, 0])
    artifact.add_uint32("fish.dac.quantizer_dim", 1024)
    artifact.add_uint32("fish.dac.n_codebooks", 9)
    artifact.add_uint32("fish.dac.codebook_size", 1024)
    artifact.add_uint32("fish.dac.semantic_codebook_size", 4096)
    artifact.add_uint32("fish.dac.codebook_dim", 8)
    artifact.add_array("fish.dac.downsample_factor", [2, 2])

    exported = 0
    for k in sorted(fused.keys()):
        mapped = _map_dac_key(k)
        if mapped is None:
            continue
        arr = fused[k]
        if mapped.endswith(".alpha"):
            alpha = arr.reshape(-1).astype(np.float32)
            beta = (alpha + 1e-9).astype(np.float32)
            artifact.parameter(mapped, alpha)
            artifact.parameter(mapped[:-len(".alpha")] + ".beta", beta)
            exported += 2
        elif mapped.endswith(".attention.wqkv.weight"):
            prefix = mapped[:-len(".wqkv.weight")]
            dim = arr.shape[1]
            if arr.shape[0] != 3 * dim:
                raise ValueError(f"Unexpected DAC wqkv shape {arr.shape} for {mapped}")
            artifact.parameter(prefix + ".q_proj.weight", arr[:dim].copy())
            artifact.parameter(prefix + ".k_proj.weight", arr[dim:2 * dim].copy())
            artifact.parameter(prefix + ".v_proj.weight", arr[2 * dim:].copy())
            exported += 3
        else:
            artifact.parameter(mapped, arr.astype(np.float32))
            exported += 1

    print(f"Converting Fish Speech S2-Pro DAC ({exported} tensors, target={target_type}) -> {dst_path}")
    artifact.write()
    print(f"Saved Fish Speech S2-Pro DAC GGUF: {dst_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fish Speech S2-Pro GGUF Conversion & Quantization")
    parser.add_argument("--model-type", required=True, choices=["dual_ar", "dac"])
    parser.add_argument("--src", required=True, help="S2-Pro checkpoint directory")
    parser.add_argument("--output", required=True, help="Output GGUF path")
    parser.add_argument("--quantize", choices=sorted(SUPPORTED_TARGETS), default="F16")
    parser.add_argument("--quant-policy", default=None)
    args = parser.parse_args()

    policy_path = args.quant_policy
    if args.model_type == "dual_ar" and args.quantize.upper() in ("Q4_K_M", "Q4_K", "Q4_0") and not policy_path:
        default_policy = Path(__file__).with_name("dual_ar_q4.json")
        if default_policy.is_file():
            policy_path = str(default_policy)
            print(f"Using bundled quality policy: {policy_path}")

    policy = QuantizationPolicy.from_file(policy_path, args.quantize) if policy_path else None
    src_dir = Path(args.src)

    if args.model_type == "dual_ar":
        convert_dual_ar(src_dir, args.output, args.quantize, policy)
    else:
        convert_dac(src_dir, args.output, args.quantize, policy)


if __name__ == "__main__":
    main()
