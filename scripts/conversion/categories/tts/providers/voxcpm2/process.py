#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
VoxCPM2 Conversion & Quantization Script.

Supports:
  - --model-type lm: converts Base MiniCPM4 + Residual LM + LocEnc + LocDiT + FSQ/projections
    from `config.json` + `model.safetensors` (or `pytorch_model.bin`) to GGUF (`F16` or `Q4_K_M`).
  - --model-type audio_vae: converts AudioVAE V2 (`audiovae.pth` / `audiovae.safetensors`) to F16 GGUF,
    fusing weight_norm (`weight_g`/`weight_v`) and computing Snake1d `beta = alpha + 1e-9`.
"""

import argparse
import json
import re
import sys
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

from conversion.common.model import ModelArtifact
from conversion.common.quantization import QuantizationPolicy, SUPPORTED_TARGETS
from conversion.common.schema_tool import load_cpp_schema


def _to_f32_numpy(tensor: torch.Tensor) -> np.ndarray:
    return tensor.detach().to(dtype=torch.float32, device="cpu").numpy()


def _load_voxcpm2_config(src_dir: Path) -> dict:
    cfg_path = src_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Expected config.json in {src_dir}")
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def map_lm_key(name: str) -> str:
    name = name.replace(".input_layernorm.", ".in_norm.")
    name = name.replace(".post_attention_layernorm.", ".post_norm.")
    name = name.replace("feat_decoder.estimator.", "feat_decoder.")
    return name


def convert_lm(
    src_dir: Path,
    dst_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> None:
    cfg = _load_voxcpm2_config(src_dir)
    lm_cfg = cfg["lm_config"]
    enc_cfg = cfg["encoder_config"]
    dit_cfg = cfg["dit_config"]
    cfm_cfg = dit_cfg["cfm_config"]
    rope_scaling = lm_cfg.get("rope_scaling", {})

    n_layers = int(lm_cfg["num_hidden_layers"])
    res_layers = int(cfg["residual_lm_num_layers"])
    enc_layers = int(enc_cfg["num_layers"])
    dit_layers = int(dit_cfg["num_layers"])

    schema = load_cpp_schema("voxcpm2_lm", [n_layers, res_layers, enc_layers, dit_layers])
    artifact = ModelArtifact(
        dst_path,
        "voxcpm2_lm",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", "VoxCPM2-LM")
    artifact.add_uint32("voxcpm2.lm.hidden_size", int(lm_cfg["hidden_size"]))
    artifact.add_uint32("voxcpm2.lm.intermediate_size", int(lm_cfg["intermediate_size"]))
    artifact.add_uint32("voxcpm2.lm.num_hidden_layers", n_layers)
    artifact.add_uint32("voxcpm2.lm.num_attention_heads", int(lm_cfg["num_attention_heads"]))
    artifact.add_uint32("voxcpm2.lm.num_key_value_heads", int(lm_cfg["num_key_value_heads"]))
    artifact.add_uint32("voxcpm2.lm.head_dim", int(lm_cfg.get("kv_channels") or (int(lm_cfg["hidden_size"]) // int(lm_cfg["num_attention_heads"]))))
    artifact.add_uint32("voxcpm2.lm.vocab_size", int(lm_cfg["vocab_size"]))
    artifact.add_uint32("voxcpm2.lm.max_position_embeddings", int(lm_cfg["max_position_embeddings"]))
    artifact.add_uint32("voxcpm2.lm.orig_max_position_embeddings", int(rope_scaling.get("original_max_position_embeddings", lm_cfg["max_position_embeddings"])))
    artifact.add_float32("voxcpm2.lm.rms_norm_eps", float(lm_cfg["rms_norm_eps"]))
    artifact.add_float32("voxcpm2.lm.rope_theta", float(lm_cfg["rope_theta"]))
    if rope_scaling.get("short_factor"):
        artifact.add_array("voxcpm2.lm.rope_short_factor", [float(x) for x in rope_scaling["short_factor"]])
    artifact.add_bool("voxcpm2.lm.use_mup", bool(lm_cfg.get("use_mup", False)))
    artifact.add_float32("voxcpm2.lm.scale_emb", float(lm_cfg.get("scale_emb", 1.0)))
    artifact.add_float32("voxcpm2.lm.scale_depth", float(lm_cfg.get("scale_depth", 1.0)))

    artifact.add_uint32("voxcpm2.residual_lm_num_layers", res_layers)
    artifact.add_bool("voxcpm2.residual_lm_no_rope", bool(cfg.get("residual_lm_no_rope", True)))
    artifact.add_uint32("voxcpm2.patch_size", int(cfg["patch_size"]))
    artifact.add_uint32("voxcpm2.feat_dim", int(cfg["feat_dim"]))
    artifact.add_uint32("voxcpm2.fsq_latent_dim", int(cfg["scalar_quantization_latent_dim"]))
    artifact.add_float32("voxcpm2.fsq_scale", float(cfg["scalar_quantization_scale"]))
    artifact.add_uint32("voxcpm2.max_length", int(cfg.get("max_length", 8192)))

    artifact.add_uint32("voxcpm2.enc.hidden_dim", int(enc_cfg["hidden_dim"]))
    artifact.add_uint32("voxcpm2.enc.ffn_dim", int(enc_cfg["ffn_dim"]))
    artifact.add_uint32("voxcpm2.enc.num_heads", int(enc_cfg["num_heads"]))
    artifact.add_uint32("voxcpm2.enc.num_layers", enc_layers)
    artifact.add_uint32("voxcpm2.enc.head_dim", int(enc_cfg.get("kv_channels") or (int(enc_cfg["hidden_dim"]) // int(enc_cfg["num_heads"]))))

    artifact.add_uint32("voxcpm2.dit.hidden_dim", int(dit_cfg["hidden_dim"]))
    artifact.add_uint32("voxcpm2.dit.ffn_dim", int(dit_cfg["ffn_dim"]))
    artifact.add_uint32("voxcpm2.dit.num_heads", int(dit_cfg["num_heads"]))
    artifact.add_uint32("voxcpm2.dit.num_layers", dit_layers)
    artifact.add_uint32("voxcpm2.dit.head_dim", int(dit_cfg.get("kv_channels") or (int(dit_cfg["hidden_dim"]) // int(dit_cfg["num_heads"]))))
    artifact.add_bool("voxcpm2.dit.mean_mode", bool(dit_cfg.get("dit_mean_mode", dit_cfg.get("mean_mode", False))))
    artifact.add_float32("voxcpm2.cfm.sigma_min", float(cfm_cfg.get("sigma_min", 1e-6)))
    artifact.add_float32("voxcpm2.cfm.inference_cfg_rate", float(cfm_cfg.get("inference_cfg_rate", 2.0)))

    st_path = src_dir / "model.safetensors"
    pt_path = src_dir / "pytorch_model.bin"
    tensors: Dict[str, torch.Tensor] = {}
    if st_path.is_file():
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                tensors[k] = f.get_tensor(k)
    elif pt_path.is_file():
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        tensors = ckpt.get("state_dict", ckpt)
    else:
        raise FileNotFoundError(f"Expected model.safetensors or pytorch_model.bin in {src_dir}")

    exported = 0
    for k in sorted(tensors.keys()):
        if k.startswith("audio_vae.") or k.endswith(".inv_freq") or k.endswith(".cos_cached") or k.endswith(".sin_cached"):
            continue
        arr = _to_f32_numpy(tensors[k])
        if k == "feat_encoder.special_token":
            arr = arr.reshape(1, -1)
        artifact.parameter(map_lm_key(k), arr)
        exported += 1

    print(f"Converting VoxCPM2 LM ({exported} tensors, target={target_type}) -> {dst_path}")
    artifact.write()
    print(f"Saved VoxCPM2 LM GGUF: {dst_path}")


def _map_vae_res_block(prefix: str, rest: str) -> str:
    # rest begins after "block.": e.g. "0.alpha", "1.weight", "2.alpha", "3.weight"
    m = re.match(r"^(\d+)\.(.*)$", rest)
    if not m:
        raise ValueError(f"Unexpected CausalResidualUnit subkey: {prefix}.{rest}")
    idx = int(m.group(1))
    leaf = m.group(2)
    if idx == 0:
        return f"{prefix}.act1.{leaf}"
    if idx == 1:
        return f"{prefix}.conv1.conv.{leaf}"
    if idx == 2:
        return f"{prefix}.act2.{leaf}"
    if idx == 3:
        return f"{prefix}.conv2.conv.{leaf}"
    raise ValueError(f"Unexpected CausalResidualUnit idx {idx}: {prefix}.{rest}")


def map_vae_key(name: str, depthwise: bool, num_dec_blocks: int) -> Optional[str]:
    if name.startswith("encoder.fc_logvar.") or name == "decoder.sr_bin_boundaries":
        return None
    if name.startswith("encoder.fc_mu."):
        return "encoder.fc_mu.conv." + name[len("encoder.fc_mu."):]
    if name.startswith("encoder.block."):
        m = re.match(r"^encoder\.block\.(\d+)\.(.*)$", name)
        if not m:
            raise ValueError(f"Unexpected encoder key: {name}")
        idx = int(m.group(1))
        rest = m.group(2)
        if idx == 0:
            return f"encoder.conv_in.conv.{rest}"
        blk_idx = idx - 1
        m2 = re.match(r"^block\.(\d+)\.(.*)$", rest)
        if not m2:
            raise ValueError(f"Unexpected encoder block key: {name}")
        sub = int(m2.group(1))
        sub_rest = m2.group(2)
        if sub in (0, 1, 2):
            m3 = re.match(r"^block\.(.*)$", sub_rest)
            return _map_vae_res_block(f"encoder.blocks.{blk_idx}.res{sub + 1}", m3.group(1))
        if sub == 3:
            return f"encoder.blocks.{blk_idx}.act.{sub_rest}"
        if sub == 4:
            return f"encoder.blocks.{blk_idx}.downconv.conv.{sub_rest}"
        raise ValueError(f"Unexpected encoder sub {sub} in {name}")

    if name.startswith("decoder.sr_cond_model."):
        m = re.match(r"^decoder\.sr_cond_model\.(\d+)\.(.*)$", name)
        if not m:
            raise ValueError(f"Unexpected sr_cond_model key: {name}")
        idx = int(m.group(1))
        offset = 2 if depthwise else 1
        return f"decoder.sr_cond.{idx - offset}.{m.group(2)}"

    if name.startswith("decoder.model."):
        m = re.match(r"^decoder\.model\.(\d+)\.(.*)$", name)
        if not m:
            raise ValueError(f"Unexpected decoder.model key: {name}")
        idx = int(m.group(1))
        rest = m.group(2)
        offset = 2 if depthwise else 1
        if depthwise:
            if idx == 0:
                return f"decoder.conv_in_dw.conv.{rest}"
            if idx == 1:
                return f"decoder.conv_in_pw.conv.{rest}"
        else:
            if idx == 0:
                return f"decoder.conv_in.conv.{rest}"

        if offset <= idx < offset + num_dec_blocks:
            blk_idx = idx - offset
            m2 = re.match(r"^block\.(\d+)\.(.*)$", rest)
            if not m2:
                raise ValueError(f"Unexpected decoder block key: {name}")
            sub = int(m2.group(1))
            sub_rest = m2.group(2)
            if sub == 0:
                return f"decoder.blocks.{blk_idx}.act.{sub_rest}"
            if sub == 1:
                return f"decoder.blocks.{blk_idx}.upconv.conv.{sub_rest}"
            if sub in (2, 3, 4):
                m3 = re.match(r"^block\.(.*)$", sub_rest)
                return _map_vae_res_block(f"decoder.blocks.{blk_idx}.res{sub - 1}", m3.group(1))
            raise ValueError(f"Unexpected decoder sub {sub} in {name}")

        if idx == offset + num_dec_blocks:
            return f"decoder.snake_out.{rest}"
        if idx == offset + num_dec_blocks + 1:
            return f"decoder.conv_out.conv.{rest}"

    raise ValueError(f"Unmapped AudioVAE key: {name}")


def convert_audio_vae(
    src_dir: Path,
    dst_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> None:
    cfg = _load_voxcpm2_config(src_dir)
    vae_cfg = cfg.get("audio_vae_config") or {
        "encoder_dim": 128,
        "encoder_rates": [2, 5, 8, 8],
        "latent_dim": 64,
        "decoder_dim": 2048,
        "decoder_rates": [8, 6, 5, 2, 2, 2],
        "depthwise": True,
        "sample_rate": 16000,
        "out_sample_rate": 48000,
        "sr_bin_boundaries": [20000, 30000, 40000],
    }

    st_path = src_dir / "audiovae.safetensors"
    pt_path = src_dir / "audiovae.pth"
    raw_tensors: Dict[str, torch.Tensor] = {}
    if st_path.is_file():
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                raw_tensors[k] = f.get_tensor(k)
    elif pt_path.is_file():
        ckpt = torch.load(str(pt_path), map_location="cpu", weights_only=True)
        raw_tensors = ckpt.get("state_dict", ckpt)
    else:
        raise FileNotFoundError(f"Expected audiovae.safetensors or audiovae.pth in {src_dir}")

    # Fuse weight_norm (weight_g + weight_v) into plain weight tensors
    fused: Dict[str, np.ndarray] = {}
    consumed = set()
    for k in sorted(raw_tensors.keys()):
        if k.endswith(".weight_g"):
            prefix = k[:-len(".weight_g")]
            v_key = prefix + ".weight_v"
            g_t = raw_tensors[k].detach().to(torch.float32)
            v_t = raw_tensors[v_key].detach().to(torch.float32)
            w_t = torch._weight_norm(v_t, g_t, dim=0)
            fused[prefix + ".weight"] = w_t.cpu().numpy()
            consumed.add(k)
            consumed.add(v_key)
    for k in sorted(raw_tensors.keys()):
        if k not in consumed:
            fused[k] = _to_f32_numpy(raw_tensors[k])

    depthwise = bool(vae_cfg.get("depthwise", True))
    dec_rates = [int(x) for x in vae_cfg["decoder_rates"]]
    enc_rates = [int(x) for x in vae_cfg["encoder_rates"]]
    sr_bounds = [int(x) for x in (vae_cfg.get("sr_bin_boundaries") or [])]

    schema = load_cpp_schema("voxcpm2_audio_vae")
    artifact = ModelArtifact(
        dst_path,
        "voxcpm2_audio_vae",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", "VoxCPM2-AudioVAE-V2")
    artifact.add_uint32("voxcpm2.vae.encoder_dim", int(vae_cfg["encoder_dim"]))
    artifact.add_array("voxcpm2.vae.encoder_rates", enc_rates)
    artifact.add_uint32("voxcpm2.vae.latent_dim", int(vae_cfg["latent_dim"]))
    artifact.add_uint32("voxcpm2.vae.decoder_dim", int(vae_cfg["decoder_dim"]))
    artifact.add_array("voxcpm2.vae.decoder_rates", dec_rates)
    artifact.add_bool("voxcpm2.vae.depthwise", depthwise)
    artifact.add_uint32("voxcpm2.vae.sample_rate", int(vae_cfg["sample_rate"]))
    artifact.add_uint32("voxcpm2.vae.out_sample_rate", int(vae_cfg.get("out_sample_rate", vae_cfg["sample_rate"])))
    if sr_bounds:
        artifact.add_array("voxcpm2.vae.sr_bin_boundaries", sr_bounds)

    exported = 0
    for k in sorted(fused.keys()):
        mapped = map_vae_key(k, depthwise=depthwise, num_dec_blocks=len(dec_rates))
        if mapped is None:
            continue
        arr = fused[k]
        if mapped.endswith(".alpha"):
            alpha = arr.reshape(-1).astype(np.float32)
            beta = (alpha + 1e-9).astype(np.float32)
            artifact.parameter(mapped, alpha)
            artifact.parameter(mapped[:-len(".alpha")] + ".beta", beta)
            exported += 2
        else:
            artifact.parameter(mapped, arr.astype(np.float32))
            exported += 1

    print(f"Converting VoxCPM2 AudioVAE V2 ({exported} tensors, target={target_type}) -> {dst_path}")
    artifact.write()
    print(f"Saved VoxCPM2 AudioVAE V2 GGUF: {dst_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VoxCPM2 GGUF Conversion & Quantization")
    parser.add_argument("--model-type", required=True, choices=["lm", "audio_vae"])
    parser.add_argument("--src", required=True, help="VoxCPM2 model directory")
    parser.add_argument("--output", required=True, help="Output GGUF path")
    parser.add_argument("--quantize", choices=sorted(SUPPORTED_TARGETS), default="F16")
    parser.add_argument("--quant-policy", default=None)
    args = parser.parse_args()

    policy_path = args.quant_policy
    if args.model_type == "lm" and args.quantize.upper() in ("Q4_K_M", "Q4_K", "Q4_0") and not policy_path:
        default_policy = Path(__file__).with_name("lm_q4.json")
        if default_policy.is_file():
            policy_path = str(default_policy)
            print(f"Using bundled quality policy: {policy_path}")

    policy = QuantizationPolicy.from_file(policy_path, args.quantize) if policy_path else None
    src_dir = Path(args.src)

    if args.model_type == "lm":
        convert_lm(src_dir, args.output, args.quantize, policy)
    else:
        convert_audio_vae(src_dir, args.output, args.quantize, policy)


if __name__ == "__main__":
    main()
