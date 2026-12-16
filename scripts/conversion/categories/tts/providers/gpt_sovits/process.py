#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified GPT-SoVITS Model Processing Script: Conversion & Quantization.
Processes one model type at a time.

Supported Model Types:
  - t2s: Text-to-Semantic Autoregressive GPT Model
  - vits: Acoustic Decoder & Vocoder Model (s2D + s2G merged)
  - bert: Chinese RoBERTa WWM Ext Large Text Encoder
  - hubert: Chinese HuBERT Speech Feature Extractor
  - speaker_encoder: ERes2NetV2 V2Pro Speaker Encoder
  - g2pw: Chinese G2PW Polyphonic Disambiguation BERT Model

Quantization Rules:
  - Schema-compatible artifacts support F16, Q4_0/Q4_1, Q5_0/Q5_1,
    Q4_K/Q4_K_M, Q8_0, and MXFP4 export.
  - Quantized targets fall back through Q8_0 to F16 when row constraints require it.
  - Small normalization parameters, biases, and scalar parameters stay in F32.
"""

import argparse
import json
import os
import re
import struct
import sys
import types
from pathlib import Path
from typing import Any, Optional, Dict, Tuple

# Ensure standard output and error use UTF-8
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import torch

# Add gguf-py to path
_SCRIPT_DIR = Path(__file__).resolve().parent


def _find_repository_root(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if (candidate / "CMakeLists.txt").is_file() and (candidate / "scripts" / "conversion" / "common").is_dir():
            return candidate
    raise RuntimeError(f"cannot locate repository root from {path}")


_REPOSITORY_ROOT = _find_repository_root(_SCRIPT_DIR)
sys.path.insert(1, str(_REPOSITORY_ROOT / "gguf-py"))
sys.path.insert(1, str(_REPOSITORY_ROOT / "scripts"))

from model_version import normalize_model_version, t2s_family_for_version
from conversion.common.model import ModelArtifact
from conversion.common.schema_tool import load_cpp_schema
from conversion.common.quantization import QuantizationPolicy, SUPPORTED_TARGETS
from conversion.common.validation import ArtifactContract, validate_artifact

VITS_ARTIFACT_CONTRACTS = {
    "v1": dict(api_version=1, symbol_version=1, family=1, semantic_stride=2,
               implementation="classic", vocoder="sovits", requires_sv=False, output_sr=32000,
               reference_sr=32000, prompt_sr=0, filter_length=2048, hop_length=640,
               window_length=2048, mel_channels=0, default_steps=0,
               feature_rate_scale=0.0, max_prompt_frames=0, upsample_rates=[10, 8, 2, 2, 2]),
    "v2": dict(api_version=2, symbol_version=2, family=2, semantic_stride=2,
               implementation="classic", vocoder="sovits", requires_sv=False, output_sr=32000,
               reference_sr=32000, prompt_sr=0, filter_length=2048, hop_length=640,
               window_length=2048, mel_channels=0, default_steps=0,
               feature_rate_scale=0.0, max_prompt_frames=0, upsample_rates=[10, 8, 2, 2, 2]),
    "v2Pro": dict(api_version=2, symbol_version=2, family=3, semantic_stride=2,
                  implementation="classic", vocoder="sovits", requires_sv=True, output_sr=32000,
                  reference_sr=32000, prompt_sr=0, filter_length=2048, hop_length=640,
                  window_length=2048, mel_channels=0, default_steps=0,
                  feature_rate_scale=0.0, max_prompt_frames=0, upsample_rates=[10, 8, 2, 2, 2]),
    "v2ProPlus": dict(api_version=2, symbol_version=2, family=3, semantic_stride=2,
                      implementation="classic", vocoder="sovits", requires_sv=True, output_sr=32000,
                      reference_sr=32000, prompt_sr=0, filter_length=2048, hop_length=640,
                      window_length=2048, mel_channels=0, default_steps=0,
                      feature_rate_scale=0.0, max_prompt_frames=0, upsample_rates=[10, 8, 2, 2, 2]),
    "v3": dict(api_version=3, symbol_version=2, family=3, semantic_stride=2,
               implementation="cfm", vocoder="bigvgan-v2", requires_sv=False, output_sr=24000,
               reference_sr=32000, prompt_sr=24000, filter_length=1024, hop_length=256,
               window_length=1024, mel_channels=100, default_steps=32,
               feature_rate_scale=1.875, max_prompt_frames=468, upsample_rates=[4, 4, 2, 2, 2, 2]),
    "v4": dict(api_version=4, symbol_version=2, family=3, semantic_stride=2,
               implementation="cfm", vocoder="hifigan", requires_sv=False, output_sr=48000,
               reference_sr=32000, prompt_sr=32000, filter_length=1280, hop_length=320,
               window_length=1280, mel_channels=100, default_steps=8, default_cfg_rate=0.0,
               feature_rate_scale=2.0, max_prompt_frames=500, upsample_rates=[10, 6, 2, 2, 2]),
    "v5dev": dict(api_version=5, symbol_version=2, family=3, semantic_stride=2,
                  implementation="cfm", vocoder="hifigan", requires_sv=False, output_sr=48000,
                  reference_sr=32000, prompt_sr=32000, filter_length=1280, hop_length=320,
                  window_length=1280, mel_channels=100, default_steps=32, default_cfg_rate=1.30,
                  feature_rate_scale=2.0, max_prompt_frames=500, upsample_rates=[10, 6, 2, 2, 2]),
    "v5turbo": dict(api_version=5, symbol_version=2, family=3, semantic_stride=2,
                    implementation="cfm", vocoder="hifigan", requires_sv=False, output_sr=48000,
                    reference_sr=32000, prompt_sr=32000, filter_length=1280, hop_length=320,
                    window_length=1280, mel_channels=100, default_steps=4, default_cfg_rate=0.0,
                    feature_rate_scale=2.0, max_prompt_frames=500, upsample_rates=[10, 6, 2, 2, 2]),
}


def write_vits_artifact_contract(writer: Any, version: str) -> None:
    contract = VITS_ARTIFACT_CONTRACTS[version]
    writer.add_string("tts.artifact.kind", "audio-decoder")
    writer.add_string("tts.artifact.implementation", contract["implementation"])
    writer.add_string("tts.vocoder.architecture", contract["vocoder"])
    writer.add_uint32("gpt_sovits.vits.api_version", contract["api_version"])
    writer.add_uint32("gpt_sovits.frontend.symbol_version", contract["symbol_version"])
    writer.add_uint32("gpt_sovits.t2s.expected_family", contract["family"])
    writer.add_uint32("gpt_sovits.vits.semantic_frame_stride", contract["semantic_stride"])
    writer.add_bool("gpt_sovits.vits.requires_speaker_embedding", contract["requires_sv"])
    writer.add_uint32("tts.audio.output_sample_rate", contract["output_sr"])
    writer.add_uint32("tts.audio.reference_sample_rate", contract["reference_sr"])
    writer.add_uint32("tts.audio.prompt_sample_rate", contract["prompt_sr"])
    writer.add_uint32("tts.audio.filter_length", contract["filter_length"])
    writer.add_uint32("tts.audio.hop_length", contract["hop_length"])
    writer.add_uint32("tts.audio.window_length", contract["window_length"])
    writer.add_uint32("tts.audio.mel_channels", contract["mel_channels"])
    writer.add_uint32("tts.inference.default_steps", contract["default_steps"])
    if "default_cfg_rate" in contract:
        writer.add_float32("tts.inference.default_cfg_rate", contract["default_cfg_rate"])
    writer.add_float32("tts.acoustic.feature_rate_scale", contract["feature_rate_scale"])
    writer.add_uint32("tts.acoustic.max_prompt_frames", contract["max_prompt_frames"])
    writer.add_array("tts.vocoder.upsample_rates", contract["upsample_rates"])


def validate_vits_gguf(path: str, version: str) -> None:
    required_metadata = {
        "gpt_sovits.version",
        "tts.artifact.kind",
        "tts.artifact.implementation",
        "tts.vocoder.architecture",
        "gpt_sovits.frontend.symbol_version",
        "gpt_sovits.t2s.expected_family",
        "tts.audio.output_sample_rate",
        "tts.acoustic.feature_rate_scale",
        "tts.acoustic.max_prompt_frames",
        "tts.vocoder.upsample_rates",
    }
    required_tensors = {
        "semantic.text_embedding.weight",
        "reference_encoder.spectral0.weight",
        "generator.pre.weight",
        "generator.post.weight",
    }
    if version in ("v3", "v4", "v5dev", "v5turbo"):
        required_tensors.add("estimator.input_projection.weight")
    validate_artifact(path, ArtifactContract.create(required_metadata, required_tensors))
    print(f"  Artifact contract validated: {path}")


# ============================================================================
# Helpers
# ============================================================================

def extract_state_dict(checkpoint: Any, path: str) -> Dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Cannot extract state_dict from {type(checkpoint)}")

    # Already a state_dict (all or mostly Tensor values)
    tensor_count = sum(1 for v in checkpoint.values() if isinstance(v, torch.Tensor))
    if tensor_count > 0 and tensor_count >= len(checkpoint) * 0.5:
        return checkpoint

    # Lightning / standard checkpoint
    if "state_dict" in checkpoint:
        inner = checkpoint["state_dict"]
        if isinstance(inner, dict):
            return inner

    # Custom model save with 'weight' key
    if "weight" in checkpoint and isinstance(checkpoint["weight"], dict):
        return checkpoint["weight"]

    # Common nested keys
    for key in ("model", "generator", "net_g", "net", "ar_model"):
        if key in checkpoint and isinstance(checkpoint[key], dict):
            return checkpoint[key]

    raise ValueError(f"Cannot extract state_dict from {path}")


class _CheckpointHParams:
    """Minimal stand-in for legacy checkpoints pickled with utils.HParams."""

    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if isinstance(value, dict):
                value = _CheckpointHParams(**value)
            setattr(self, key, value)

    def __getitem__(self, key: str) -> Any:
        return getattr(self, key)


def load_torch_checkpoint(path: str) -> Any:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except ModuleNotFoundError as error:
        if error.name != "utils" or "utils" in sys.modules:
            raise

    legacy_utils = types.ModuleType("utils")
    legacy_utils.HParams = _CheckpointHParams
    previous_module = sys.modules.get("utils")
    sys.modules["utils"] = legacy_utils
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    finally:
        if previous_module is None:
            sys.modules.pop("utils", None)
        else:
            sys.modules["utils"] = previous_module


def load_checkpoint_with_metadata(path: str) -> Tuple[Dict[str, torch.Tensor], Any]:
    print(f"  Loading checkpoint: {path}")
    checkpoint = load_torch_checkpoint(path)
    return extract_state_dict(checkpoint, path), checkpoint


def load_checkpoint(path: str) -> Dict[str, torch.Tensor]:
    state_dict, _ = load_checkpoint_with_metadata(path)
    return state_dict


def checkpoint_config_value(checkpoint: Any, *keys: str) -> Any:
    value = checkpoint
    for key in keys:
        if isinstance(value, dict):
            value = value.get(key)
        else:
            value = getattr(value, key, None)
        if value is None:
            return None
    return value


def resolve_checkpoint_int(
    checkpoint: Any,
    config_path: Tuple[str, ...],
    override: Optional[int],
    label: str,
) -> int:
    detected = checkpoint_config_value(checkpoint, *config_path)
    if detected is not None:
        detected = int(detected)
        if detected <= 0:
            raise ValueError(f"Checkpoint {label} must be positive, got {detected}")
        if override is not None and override != detected:
            raise ValueError(
                f"--{label}={override} conflicts with checkpoint {'.'.join(config_path)}={detected}"
            )
        return detected
    if override is None:
        raise ValueError(
            f"Checkpoint does not declare {'.'.join(config_path)}; pass --{label} explicitly"
        )
    if override <= 0:
        raise ValueError(f"--{label} must be positive")
    return override


def tensor_to_fp16(t: torch.Tensor) -> np.ndarray:
    """Convert a PyTorch tensor to float16 numpy array."""
    t = t.detach().cpu()
    if t.dtype != torch.float16:
        t = t.half()
    return t.contiguous().numpy()


def tensor_to_fp32(t: torch.Tensor) -> np.ndarray:
    """Convert a PyTorch tensor to float32 numpy array."""
    t = t.detach().cpu()
    if t.dtype != torch.float32:
        t = t.float()
    return t.contiguous().numpy()


def weight_array(t: torch.Tensor, target_type: str) -> np.ndarray:
    """Preserve FP32 source weights whenever forge-quantize will quantize them."""
    return tensor_to_fp16(t) if target_type.upper() == "F16" else tensor_to_fp32(t)


def fold_weight_norm_parameters(state_dict: Dict[str, torch.Tensor]) -> int:
    """Replace PyTorch weight-norm g/v pairs with canonical weight tensors."""
    folded = 0
    for v_key in [key for key in state_dict if key.endswith(".weight_v")]:
        base_name = v_key[:-len(".weight_v")]
        g_key = base_name + ".weight_g"
        if g_key not in state_dict:
            continue

        v = state_dict[v_key]
        g = state_dict[g_key]
        if g.ndim != v.ndim:
            matching_dims = [index for index, size in enumerate(v.shape) if size == g.numel()]
            if len(matching_dims) != 1:
                raise ValueError(
                    f"Cannot align WeightNorm scale for {base_name}: "
                    f"g={tuple(g.shape)}, v={tuple(v.shape)}"
                )
            aligned_shape = [1] * v.ndim
            aligned_shape[matching_dims[0]] = g.numel()
            g = g.reshape(aligned_shape)
        varying_dims = [index for index, size in enumerate(g.shape) if size != 1]
        if len(varying_dims) > 1:
            raise ValueError(
                f"Cannot infer WeightNorm dimension for {base_name}: "
                f"g={tuple(g.shape)}, v={tuple(v.shape)}"
            )
        norm_dim = varying_dims[0] if varying_dims else 0
        if g.shape[norm_dim] not in (1, v.shape[norm_dim]):
            raise ValueError(
                f"WeightNorm shape mismatch for {base_name}: "
                f"g={tuple(g.shape)}, v={tuple(v.shape)}"
            )

        reduce_dims = tuple(index for index in range(v.ndim) if index != norm_dim)
        v_float = v.float()
        norm = torch.linalg.vector_norm(v_float, ord=2, dim=reduce_dims, keepdim=True)
        state_dict[base_name + ".weight"] = g.float() * (v_float / (norm + 1e-12))
        del state_dict[v_key]
        del state_dict[g_key]
        folded += 1
    return folded


def exponentiate_snake_parameters(state_dict: Dict[str, torch.Tensor]) -> int:
    """Materialize BigVGAN SnakeBeta parameters from checkpoint log-space."""
    converted = 0
    for name, value in list(state_dict.items()):
        if name.endswith(".act.alpha") or name.endswith(".act.beta"):
            state_dict[name] = torch.exp(value.float())
            converted += 1
    return converted


def materialize_alias_free_filters(state_dict: Dict[str, torch.Tensor]) -> int:
    """Expand BigVGAN anti-alias filters to their final per-channel tensors."""
    suffixes = (
        (".upsample.filter", ".upsample.filter_repeated"),
        (".downsample.lowpass.filter", ".downsample.filter_repeated"),
    )
    converted = 0
    for source_name in list(state_dict):
        matched = next((pair for pair in suffixes if source_name.endswith(pair[0])), None)
        if matched is None:
            continue
        prefix = source_name[:-len(matched[0])]
        alpha_name = prefix + ".act.alpha"
        if alpha_name not in state_dict:
            raise ValueError(f"Missing channel parameter {alpha_name} for alias-free filter")
        channels = state_dict[alpha_name].numel()
        kernel = state_dict[source_name].detach().float().reshape(-1)
        state_dict[prefix + matched[1]] = kernel.reshape(1, 1, -1).repeat(channels, 1, 1)
        del state_dict[source_name]
        converted += 1
    return converted


def fold_conv_batch_norm(
    state_dict: Dict[str, torch.Tensor],
    conv_name: str,
    batch_norm_name: Optional[str],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold an inference BatchNorm2d into its preceding Conv2d."""
    weight_name = conv_name + ".weight"
    if weight_name not in state_dict:
        raise ValueError(f"Missing speaker encoder convolution {weight_name}")
    weight = state_dict[weight_name].detach().float()
    conv_bias = state_dict.get(conv_name + ".bias")
    bias = conv_bias.detach().float() if conv_bias is not None else torch.zeros(weight.shape[0])
    if batch_norm_name is None:
        return weight, bias
    required = {
        suffix: batch_norm_name + suffix
        for suffix in (".weight", ".bias", ".running_mean", ".running_var")
    }
    missing = [name for name in required.values() if name not in state_dict]
    if missing:
        raise ValueError(f"Missing speaker encoder BatchNorm tensors: {', '.join(missing)}")
    gamma = state_dict[required[".weight"]].detach().float()
    beta = state_dict[required[".bias"]].detach().float()
    mean = state_dict[required[".running_mean"]].detach().float()
    variance = state_dict[required[".running_var"]].detach().float()
    scale = gamma / torch.sqrt(variance + 1e-5)
    return weight * scale.reshape(-1, 1, 1, 1), (bias - mean) * scale + beta


def speaker_encoder_convolutions(
    state_dict: Dict[str, torch.Tensor],
) -> list[Tuple[str, Optional[str], str]]:
    """Return source Conv/BN pairs and their canonical C++ module paths."""
    entries: list[Tuple[str, Optional[str], str]] = [("conv1", "bn1", "input")]
    stage_blocks = (3, 4, 6, 3)
    for stage, block_count in enumerate(stage_blocks, start=1):
        uses_aff = stage >= 3
        for block in range(block_count):
            source = f"layer{stage}.{block}"
            target = f"stage{stage}.blocks.{block}"
            entries.append((source + ".conv1", source + ".bn1", target + ".first"))
            for branch in range(4):
                entries.append((
                    f"{source}.convs.{branch}", f"{source}.bns.{branch}",
                    f"{target}.branches.{branch}"))
                if uses_aff and branch > 0:
                    fuse_source = f"{source}.fuse_models.{branch - 1}.local_att"
                    fuse_target = f"{target}.fusions.{branch - 1}"
                    entries.append((fuse_source + ".0", fuse_source + ".1", fuse_target + ".first"))
                    entries.append((fuse_source + ".3", fuse_source + ".4", fuse_target + ".second"))
            entries.append((source + ".conv3", source + ".bn3", target + ".output"))
            shortcut = source + ".shortcut.0.weight"
            if shortcut in state_dict:
                entries.append((source + ".shortcut.0", source + ".shortcut.1", target + ".shortcut"))
    entries.append(("layer3_ds", None, "stage3_downsample"))
    for source, target in (("fuse34", "output_fusion"),):
        entries.append((source + ".local_att.0", source + ".local_att.1", target + ".first"))
        entries.append((source + ".local_att.3", source + ".local_att.4", target + ".second"))
    return entries


# ============================================================================
# Topology Inspection
# ============================================================================

def inspect_t2s_topology(sd: Dict[str, torch.Tensor]) -> Tuple[int, int]:
    # 1. Detect layer count
    max_layer = -1
    for key in sd.keys():
        m = re.match(r"(?:model\.)?h\.layers\.(\d+)\.", key)
        if m:
            max_layer = max(max_layer, int(m.group(1)))
        else:
            m2 = re.match(r"(?:model\.)?h\.(\d+)\.", key)
            if m2:
                max_layer = max(max_layer, int(m2.group(1)))
    if max_layer < 0:
        raise ValueError("T2S checkpoint contains no transformer layers")
    n_layers = max_layer + 1

    # 2. Detect hidden dimension
    hidden_dim = None
    for key in ["ar_text_embedding.word_embeddings.weight", "model.ar_text_embedding.word_embeddings.weight"]:
        if key in sd:
            hidden_dim = sd[key].shape[1]
            break

    if hidden_dim is None:
        raise ValueError("T2S checkpoint contains no text embedding tensor")
    return n_layers, hidden_dim


def inspect_vits_hidden_dim(sd: Dict[str, torch.Tensor]) -> int:
    hidden_dim = None
    for k in sd.keys():
        if "enc_p.proj.weight" in k:
            hidden_dim = sd[k].shape[1] // 2  # PyTorch shape is [384, 192]
            break

    if hidden_dim is None:
        raise ValueError("VITS checkpoint contains no enc_p.proj.weight tensor")
    return hidden_dim


# ============================================================================
# Key Mapping & Conversion Implementations
# ============================================================================

def map_t2s_key(pt_key: str) -> Optional[str]:
    """Map a PyTorch T2S key to the canonical C++ Module path."""
    clean = pt_key
    for prefix in ("model.", "ar_model."):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]

    if clean == "ar_text_embedding.word_embeddings.weight":
        return "word_embeddings.weight"
    if clean == "ar_audio_embedding.word_embeddings.weight":
        return "audio_embeddings.weight"
    if clean in ("bert_proj.weight", "bert_proj.bias"):
        return clean
    if clean in ("ar_text_position.alpha", "ar_text_position_alpha"):
        return "text_position_alpha"
    if clean in ("ar_audio_position.alpha", "ar_audio_position_alpha"):
        return "audio_position_alpha"
    if clean == "ar_predict_layer.weight":
        return "predict.weight"

    # Fused QKV
    if re.match(r"h\.layers\.(\d+)\.self_attn\.in_proj_weight", clean):
        return "__SPLIT_QKV__"
    if re.match(r"h\.layers\.(\d+)\.self_attn\.in_proj_bias", clean):
        return "__SPLIT_QKV_BIAS__"

    # Transformer layers
    for norm in ("norm1", "norm2", "ln_1", "ln_2"):
        m = re.match(rf"h\.layers\.(\d+)\.{norm}\.(weight|bias)", clean)
        if m:
            layer = m.group(1)
            suffix = m.group(2)
            target_norm = "norm1" if norm in ("norm1", "ln_1") else "norm2"
            target_norm = "ln1" if target_norm == "norm1" else "ln2"
            return f"decoder.layers.{layer}.{target_norm}.{suffix}"
        
        m = re.match(rf"h\.(\d+)\.{norm}\.(weight|bias)", clean)
        if m:
            layer = m.group(1)
            suffix = m.group(2)
            target_norm = "norm1" if norm in ("norm1", "ln_1") else "norm2"
            target_norm = "ln1" if target_norm == "norm1" else "ln2"
            return f"decoder.layers.{layer}.{target_norm}.{suffix}"

    for fc in ("linear1", "linear2", "mlp.c_fc", "mlp.c_proj"):
        m = re.match(rf"h\.layers\.(\d+)\.{fc}\.(weight|bias)", clean)
        if m:
            layer = m.group(1)
            suffix = m.group(2)
            target_fc = "linear1" if fc in ("linear1", "mlp.c_fc") else "linear2"
            target_fc = "w1" if target_fc == "linear1" else "w2"
            return f"decoder.layers.{layer}.ffn.{target_fc}.{suffix}"
            
        m = re.match(rf"h\.(\d+)\.{fc}\.(weight|bias)", clean)
        if m:
            layer = m.group(1)
            suffix = m.group(2)
            target_fc = "linear1" if fc in ("linear1", "mlp.c_fc") else "linear2"
            target_fc = "w1" if target_fc == "linear1" else "w2"
            return f"decoder.layers.{layer}.ffn.{target_fc}.{suffix}"

    # Self-attention out-projection
    m = re.match(r"h\.layers\.(\d+)\.self_attn\.out_proj\.(weight|bias)", clean)
    if m:
        return f"decoder.layers.{m.group(1)}.self_attn.out_proj.{m.group(2)}"
    m = re.match(r"h\.(\d+)\.self_attn\.out_proj\.(weight|bias)", clean)
    if m:
        return f"decoder.layers.{m.group(1)}.self_attn.out_proj.{m.group(2)}"
    m = re.match(r"h\.(\d+)\.attn\.out_proj\.(weight|bias)", clean)
    if m:
        return f"decoder.layers.{m.group(1)}.self_attn.out_proj.{m.group(2)}"

    # Supported split-projection checkpoint layout
    m = re.match(r"h\.layers\.(\d+)\.self_attn\.(q|k|v)_proj\.(weight|bias)", clean)
    if m:
        return f"decoder.layers.{m.group(1)}.self_attn.{m.group(2)}_proj.{m.group(3)}"
    m = re.match(r"h\.(\d+)\.self_attn\.(q|k|v)_proj\.(weight|bias)", clean)
    if m:
        return f"decoder.layers.{m.group(1)}.self_attn.{m.group(2)}_proj.{m.group(3)}"
    m = re.match(r"h\.(\d+)\.attn\.(q|k|v)_proj\.(weight|bias)", clean)
    if m:
        return f"decoder.layers.{m.group(1)}.self_attn.{m.group(2)}_proj.{m.group(3)}"

    return None


def map_g2p_en_key(npz_key: str) -> Optional[str]:
    """Map g2p_en checkpoint20.npz array names to the inference Module tree."""
    mapping = {
        "enc_emb": "enc_emb.weight",
        "enc_w_ih": "enc_gru.ih.weight",
        "enc_b_ih": "enc_gru.ih.bias",
        "enc_w_hh": "enc_gru.hh.weight",
        "enc_b_hh": "enc_gru.hh.bias",
        "dec_emb": "dec_emb.weight",
        "dec_w_ih": "dec_gru.ih.weight",
        "dec_b_ih": "dec_gru.ih.bias",
        "dec_w_hh": "dec_gru.hh.weight",
        "dec_b_hh": "dec_gru.hh.bias",
        "fc_w": "fc.weight",
        "fc_b": "fc.bias",
    }
    return mapping.get(npz_key)


def map_g2pw_bert_key(pt_key: str) -> Optional[str]:
    """Map G2PW BertModel state_dict names to the canonical C++ Module tree."""
    embeddings = {
        "bert.embeddings.word_embeddings.weight": "word_embeddings.weight",
        "bert.embeddings.position_embeddings.weight": "position_embeddings.weight",
        "bert.embeddings.token_type_embeddings.weight": "token_type_embeddings.weight",
        "bert.embeddings.LayerNorm.weight": "embeddings_ln.weight",
        "bert.embeddings.LayerNorm.bias": "embeddings_ln.bias",
    }
    if pt_key in embeddings:
        return embeddings[pt_key]
    match = re.fullmatch(r"bert\.encoder\.layer\.(\d+)\.(.+)", pt_key)
    if not match or int(match.group(1)) >= 12:
        return None
    layer, suffix = match.groups()
    suffixes = {
        "attention.self.query.weight": "self_attn.q_proj.weight",
        "attention.self.query.bias": "self_attn.q_proj.bias",
        "attention.self.key.weight": "self_attn.k_proj.weight",
        "attention.self.key.bias": "self_attn.k_proj.bias",
        "attention.self.value.weight": "self_attn.v_proj.weight",
        "attention.self.value.bias": "self_attn.v_proj.bias",
        "attention.output.dense.weight": "self_attn.out_proj.weight",
        "attention.output.dense.bias": "self_attn.out_proj.bias",
        "attention.output.LayerNorm.weight": "norm1.weight",
        "attention.output.LayerNorm.bias": "norm1.bias",
        "intermediate.dense.weight": "ffn.w1.weight",
        "intermediate.dense.bias": "ffn.w1.bias",
        "output.dense.weight": "ffn.w2.weight",
        "output.dense.bias": "ffn.w2.bias",
        "output.LayerNorm.weight": "norm2.weight",
        "output.LayerNorm.bias": "norm2.bias",
    }
    target = suffixes.get(suffix)
    return f"encoder.layers.{layer}.{target}" if target else None


def _pb_read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _pb_iter_fields(buf: memoryview):
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _pb_read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x07
        if wire_type == 0:
            val, pos = _pb_read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            yield field_num, wire_type, bytes(buf[pos:pos + 8])
            pos += 8
        elif wire_type == 2:
            length, pos = _pb_read_varint(buf, pos)
            yield field_num, wire_type, buf[pos:pos + length]
            pos += length
        elif wire_type == 5:
            yield field_num, wire_type, bytes(buf[pos:pos + 4])
            pos += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")


def _pb_parse_tensor_proto(buf: memoryview) -> Tuple[str, np.ndarray]:
    dims = []
    data_type = 1
    name = ""
    raw_data = None
    float_vals = []
    int64_vals = []
    for field_num, wire_type, val in _pb_iter_fields(buf):
        if field_num == 1:
            if wire_type == 2:
                p = 0
                while p < len(val):
                    d, p = _pb_read_varint(val, p)
                    dims.append(d)
            else:
                dims.append(val)
        elif field_num == 2:
            data_type = int(val)
        elif field_num == 4:
            if wire_type == 2:
                float_vals.extend(np.frombuffer(val, dtype="<f4").tolist())
            else:
                float_vals.append(struct.unpack("<f", val)[0])
        elif field_num == 7:
            if wire_type == 2:
                p = 0
                while p < len(val):
                    v, p = _pb_read_varint(val, p)
                    int64_vals.append(v - (1 << 64) if v >= (1 << 63) else v)
            else:
                int64_vals.append(val - (1 << 64) if val >= (1 << 63) else val)
        elif field_num == 8:
            name = bytes(val).decode("utf-8")
        elif field_num == 9:
            raw_data = val

    np_dtypes = {1: np.dtype("<f4"), 6: np.dtype("<i4"), 7: np.dtype("<i8"), 10: np.dtype("<f2")}
    if data_type not in np_dtypes:
        raise ValueError(f"Unsupported ONNX TensorProto data_type={data_type} for {name}")
    dtype = np_dtypes[data_type]
    if raw_data is not None:
        arr = np.frombuffer(raw_data, dtype=dtype).copy()
    elif float_vals:
        arr = np.asarray(float_vals, dtype=dtype)
    elif int64_vals:
        arr = np.asarray(int64_vals, dtype=dtype)
    else:
        arr = np.zeros(tuple(dims) if dims else (), dtype=dtype)
    if dims:
        arr = arr.reshape(tuple(dims))
    elif arr.size == 1:
        arr = arr.reshape(())
    return name, arr


def _pb_parse_node_proto(buf: memoryview) -> Tuple[str, list[str], list[str]]:
    op_type = ""
    inputs = []
    outputs = []
    for field_num, _, val in _pb_iter_fields(buf):
        if field_num == 1:
            inputs.append(bytes(val).decode("utf-8"))
        elif field_num == 2:
            outputs.append(bytes(val).decode("utf-8"))
        elif field_num == 4:
            op_type = bytes(val).decode("utf-8")
    return op_type, inputs, outputs


def load_onnx_graph_tensors_and_nodes(onnx_path: str) -> Tuple[Dict[str, np.ndarray], list[Tuple[str, list[str], list[str]]]]:
    """Load ONNX initializers and nodes using onnxruntime/onnx if available or stdlib protobuf."""
    raw = Path(onnx_path).read_bytes()
    graph_buf = None
    for field_num, wire_type, val in _pb_iter_fields(memoryview(raw)):
        if field_num == 7 and wire_type == 2:
            graph_buf = val
            break
    if graph_buf is None:
        raise ValueError(f"ONNX file contains no GraphProto: {onnx_path}")
    initializers: Dict[str, np.ndarray] = {}
    nodes: list[Tuple[str, list[str], list[str]]] = []
    for field_num, wire_type, val in _pb_iter_fields(graph_buf):
        if wire_type != 2:
            continue
        if field_num == 1:
            nodes.append(_pb_parse_node_proto(val))
        elif field_num == 5:
            tname, arr = _pb_parse_tensor_proto(val)
            if tname:
                initializers[tname] = arr
    return initializers, nodes


def build_g2pw_sparse_descriptors(
    polyphonic_chars: list[Tuple[str, str]],
    bopomofo_to_pinyin: Dict[str, str],
    descriptor_bias: np.ndarray,
    char_descriptor: np.ndarray,
    second_order_descriptor: np.ndarray,
    num_pos: int = 11,
) -> Dict[str, Any]:
    """Pack dense G2PW conditional descriptor tables losslessly into sparse valid (char, phoneme) entries."""
    labels = sorted({phoneme for _, phoneme in polyphonic_chars})
    char2phonemes: Dict[str, list[int]] = {}
    for ch, phoneme in polyphonic_chars:
        char2phonemes.setdefault(ch, []).append(labels.index(phoneme))
    chars = sorted(char2phonemes.keys())

    phoneme_labels = []
    for bp in labels:
        tone = bp[-1:]
        base = bp[:-1]
        py_base = bopomofo_to_pinyin.get(base)
        phoneme_labels.append(f"{py_base}{tone}" if py_base and tone in "12345" else "")

    bias_row = np.asarray(descriptor_bias, dtype=np.float64).reshape(-1)
    char_desc = np.asarray(char_descriptor, dtype=np.float64)
    sec_desc = np.asarray(second_order_descriptor, dtype=np.float64)

    char_offsets = [0]
    pair_phoneme_ids = []
    pair_rows = []
    for c_idx, ch in enumerate(chars):
        for p_idx in char2phonemes[ch]:
            pair_phoneme_ids.append(p_idx)
            sec_slice = sec_desc[c_idx * num_pos : (c_idx + 1) * num_pos, p_idx]
            logits = bias_row[p_idx] + char_desc[c_idx, p_idx] + sec_slice
            weights = 1.0 / (1.0 + np.exp(-logits))
            pair_rows.append(weights.astype(np.float32))
        char_offsets.append(len(pair_phoneme_ids))

    return {
        "polyphonic_chars": chars,
        "phoneme_labels": phoneme_labels,
        "char_offsets": np.asarray(char_offsets, dtype=np.uint32),
        "pair_phoneme_ids": np.asarray(pair_phoneme_ids, dtype=np.uint32),
        "descriptor_weights": np.vstack(pair_rows).astype(np.float32),
    }


def extract_g2pw_state_dict(onnx_path: str) -> Dict[str, np.ndarray]:
    """Recover canonical PyTorch-layout BERT + classifier weights from G2PW ONNX."""
    initializers, nodes = load_onnx_graph_tensors_and_nodes(onnx_path)
    matmul_rhs_by_output: Dict[str, str] = {}
    for op_type, inputs, outputs in nodes:
        if op_type == "MatMul" and len(inputs) == 2 and outputs and inputs[1] in initializers:
            matmul_rhs_by_output[outputs[0]] = inputs[1]

    state: Dict[str, np.ndarray] = {}
    for op_type, inputs, _ in nodes:
        if op_type != "Add" or len(inputs) != 2:
            continue
        bias_name = None
        matmul_out = None
        for inp in inputs:
            if inp.endswith(".bias") and inp.startswith("bert.encoder.layer."):
                bias_name = inp
            elif inp in matmul_rhs_by_output:
                matmul_out = inp
        if bias_name is not None and matmul_out is not None:
            weight_key = bias_name[:-len(".bias")] + ".weight"
            canonical_w = map_g2pw_bert_key(weight_key)
            if canonical_w is not None:
                # ONNX MatMul stores (in_features, out_features); transpose to PyTorch/GGML (out, in).
                state[canonical_w] = np.ascontiguousarray(initializers[matmul_rhs_by_output[matmul_out]].T)

    for key, arr in initializers.items():
        if key in ("pos_classifier.weight", "pos_classifier.bias", "classifier.weight", "classifier.bias"):
            state[key] = arr
            continue
        canonical = map_g2pw_bert_key(key)
        if canonical is not None and canonical not in state:
            state[canonical] = arr

    for req in ("descriptor_bias.weight", "char_descriptor.weight", "second_order_descriptor.weight"):
        if req not in initializers:
            raise ValueError(f"G2PW ONNX is missing required initializer: {req}")
        state[req] = initializers[req]
    return state


def map_bert_key(pt_key: str) -> Optional[str]:
    """Map Hugging Face BERT names to the inference Module tree."""
    embeddings = {
        "bert.embeddings.word_embeddings.weight": "word_embeddings.weight",
        "bert.embeddings.position_embeddings.weight": "position_embeddings.weight",
        "bert.embeddings.token_type_embeddings.weight": "token_type_embeddings.weight",
        "bert.embeddings.LayerNorm.weight": "embeddings_ln.weight",
        "bert.embeddings.LayerNorm.bias": "embeddings_ln.bias",
    }
    if pt_key in embeddings:
        return embeddings[pt_key]
    match = re.fullmatch(r"bert\.encoder\.layer\.(\d+)\.(.+)", pt_key)
    if not match or int(match.group(1)) >= 22:
        return None
    layer, suffix = match.groups()
    suffixes = {
        "attention.self.query.weight": "self_attn.q_proj.weight",
        "attention.self.query.bias": "self_attn.q_proj.bias",
        "attention.self.key.weight": "self_attn.k_proj.weight",
        "attention.self.key.bias": "self_attn.k_proj.bias",
        "attention.self.value.weight": "self_attn.v_proj.weight",
        "attention.self.value.bias": "self_attn.v_proj.bias",
        "attention.output.dense.weight": "self_attn.out_proj.weight",
        "attention.output.dense.bias": "self_attn.out_proj.bias",
        "attention.output.LayerNorm.weight": "norm1.weight",
        "attention.output.LayerNorm.bias": "norm1.bias",
        "intermediate.dense.weight": "ffn.w1.weight",
        "intermediate.dense.bias": "ffn.w1.bias",
        "output.dense.weight": "ffn.w2.weight",
        "output.dense.bias": "ffn.w2.bias",
        "output.LayerNorm.weight": "norm2.weight",
        "output.LayerNorm.bias": "norm2.bias",
    }
    target = suffixes.get(suffix)
    return f"encoder.layers.{layer}.{target}" if target else None


def map_hubert_key(pt_key: str) -> Optional[str]:
    """Map Hugging Face HuBERT names to the inference Module tree."""
    fixed = {
        "encoder.pos_conv_embed.conv.weight": "position_encoder.weight",
        "encoder.pos_conv_embed.conv.bias": "position_encoder.bias",
        "feature_extractor.conv_layers.0.layer_norm.weight": "feature_extractor.first_norm.weight",
        "feature_extractor.conv_layers.0.layer_norm.bias": "feature_extractor.first_norm.bias",
        "feature_projection.layer_norm.weight": "feature_projection.norm.weight",
        "feature_projection.layer_norm.bias": "feature_projection.norm.bias",
        "feature_projection.projection.weight": "feature_projection.projection.weight",
        "feature_projection.projection.bias": "feature_projection.projection.bias",
        "encoder.layer_norm.weight": "encoder_ln.weight",
        "encoder.layer_norm.bias": "encoder_ln.bias",
    }
    if pt_key in fixed:
        return fixed[pt_key]
    match = re.fullmatch(r"feature_extractor\.conv_layers\.(\d+)\.conv\.weight", pt_key)
    if match and int(match.group(1)) < 7:
        return f"feature_extractor.layers.{match.group(1)}.weight"
    match = re.fullmatch(r"encoder\.layers\.(\d+)\.(.+)", pt_key)
    if not match or int(match.group(1)) >= 12:
        return None
    layer, suffix = match.groups()
    suffixes = {
        "attention.q_proj.weight": "self_attn.q_proj.weight",
        "attention.q_proj.bias": "self_attn.q_proj.bias",
        "attention.k_proj.weight": "self_attn.k_proj.weight",
        "attention.k_proj.bias": "self_attn.k_proj.bias",
        "attention.v_proj.weight": "self_attn.v_proj.weight",
        "attention.v_proj.bias": "self_attn.v_proj.bias",
        "attention.out_proj.weight": "self_attn.out_proj.weight",
        "attention.out_proj.bias": "self_attn.out_proj.bias",
        "layer_norm.weight": "norm1.weight",
        "layer_norm.bias": "norm1.bias",
        "feed_forward.intermediate_dense.weight": "ffn.w1.weight",
        "feed_forward.intermediate_dense.bias": "ffn.w1.bias",
        "feed_forward.output_dense.weight": "ffn.w2.weight",
        "feed_forward.output_dense.bias": "ffn.w2.bias",
        "final_layer_norm.weight": "norm2.weight",
        "final_layer_norm.bias": "norm2.bias",
    }
    target = suffixes.get(suffix)
    return f"encoder.layers.{layer}.{target}" if target else None


def canonicalize_vits_name(name: str, version: str) -> Optional[str]:
    """Translate a GPT-SoVITS checkpoint path to the C++ Module path."""
    if name in {
        "cfm.estimator.rotary_embed.inv_freq",
        "linear_mel.weight", "linear_mel.bias",
        "quantizer.vq.layers.0._codebook.cluster_size",
        "quantizer.vq.layers.0._codebook.embed_avg",
        "quantizer.vq.layers.0._codebook.inited",
    }:
        return None

    if name.startswith("cfm.estimator.d_embed.") and version in ("v5dev", "v5turbo"):
        return None

    fixed_prefixes = (
        ("enc_p.ssl_proj.", "semantic.ssl_projection."),
        ("enc_p.proj.", "semantic.output_projection."),
        ("enc_p.text_embedding.", "semantic.text_embedding."),
        ("enc_p.mrte.c_pre.", "semantic.mrte.semantic_proj."),
        ("enc_p.mrte.text_pre.", "semantic.mrte.text_proj."),
        ("enc_p.mrte.cross_attention.conv_q.", "semantic.mrte.q_proj."),
        ("enc_p.mrte.cross_attention.conv_k.", "semantic.mrte.k_proj."),
        ("enc_p.mrte.cross_attention.conv_v.", "semantic.mrte.v_proj."),
        ("enc_p.mrte.cross_attention.conv_o.", "semantic.mrte.out_proj."),
        ("enc_p.mrte.c_post.", "semantic.mrte.result_proj."),
        ("ref_enc.spectral.0.fc.", "reference_encoder.spectral0."),
        ("ref_enc.spectral.3.fc.", "reference_encoder.spectral3."),
        ("ref_enc.temporal.0.conv1.conv.", "reference_encoder.temporal0."),
        ("ref_enc.temporal.1.conv1.conv.", "reference_encoder.temporal1."),
        ("ref_enc.slf_attn.w_qs.", "reference_encoder.q_proj."),
        ("ref_enc.slf_attn.w_ks.", "reference_encoder.k_proj."),
        ("ref_enc.slf_attn.w_vs.", "reference_encoder.v_proj."),
        ("ref_enc.slf_attn.fc.", "reference_encoder.attention_out."),
        ("ref_enc.fc.fc.", "reference_encoder.output."),
        ("ssl_proj.", "prompt_ssl_projection."),
        ("bridge.0.", "bridge_projection."),
        ("sv_emb.", "speaker.projection."),
        ("prelu.", "speaker.activation."),
        ("ge_to512.", "speaker.output_projection."),
        ("dec.conv_pre.", "generator.pre."),
        ("dec.cond.", "generator.condition."),
        ("dec.conv_post.", "generator.post."),
        ("cfm.estimator.input_embed.proj.", "estimator.input_projection."),
        ("cfm.estimator.proj_out.", "estimator.output_projection."),
        ("cfm.estimator.d_embed.time_mlp.0.", "estimator.delta_embedding.first."),
        ("cfm.estimator.d_embed.time_mlp.2.", "estimator.delta_embedding.second."),
        ("cfm.estimator.time_embed.time_mlp.0.", "estimator.time_embedding.first."),
        ("cfm.estimator.time_embed.time_mlp.2.", "estimator.time_embedding.second."),
        ("cfm.estimator.input_embed.conv_pos_embed.conv1d.0.", "estimator.position_convolution.first."),
        ("cfm.estimator.input_embed.conv_pos_embed.conv1d.2.", "estimator.position_convolution.second."),
        ("cfm.estimator.norm_out.linear.", "estimator.final_norm.linear."),
    )
    for source, target in fixed_prefixes:
        if name.startswith(source):
            return target + name[len(source):]

    if name == "quantizer.vq.layers.0._codebook.embed":
        return "quantizer.codebook.weight"

    encoder = re.match(r"enc_p\.(encoder_ssl|encoder_text|encoder2)\.(.+)", name)
    if encoder:
        stack = {"encoder_ssl": "ssl_encoder", "encoder_text": "text_encoder",
                 "encoder2": "output_encoder"}[encoder.group(1)]
        rest = encoder.group(2)
        patterns = (
            (r"attn_layers\.(\d+)\.conv_([qkvo])\.(.+)",
             lambda m: f"layers.{m.group(1)}.{ {'q':'q_proj','k':'k_proj','v':'v_proj','o':'out_proj'}[m.group(2)]}.{m.group(3)}"),
            (r"attn_layers\.(\d+)\.emb_rel_([kv])",
             lambda m: f"layers.{m.group(1)}.relative_{'key' if m.group(2) == 'k' else 'value'}"),
            (r"norm_layers_([12])\.(\d+)\.(.+)",
             lambda m: f"layers.{m.group(2)}.norm{m.group(1)}.{m.group(3)}"),
            (r"ffn_layers\.(\d+)\.conv_([12])\.(.+)",
             lambda m: f"layers.{m.group(1)}.ffn{m.group(2)}.{m.group(3)}"),
        )
        for pattern, build in patterns:
            match = re.fullmatch(pattern, rest)
            if match:
                return f"semantic.{stack}.{build(match)}"

    upsample = re.fullmatch(r"dec\.ups\.(\d+)(?:\.0)?\.(weight|bias)", name)
    if upsample:
        return f"generator.upsample.{upsample.group(1)}.{upsample.group(2)}"
    residual = re.fullmatch(r"dec\.resblocks\.(\d+)\.convs([12])\.(\d+)\.(weight|bias)", name)
    if residual:
        return (f"generator.residuals.{residual.group(1)}.conv{residual.group(2)}."
                f"{residual.group(3)}.{residual.group(4)}")
    activation = re.fullmatch(
        r"dec\.resblocks\.(\d+)\.activations\.(\d+)\.(act\.(alpha|beta)|"
        r"(upsample|downsample)\.filter_repeated)", name)
    if activation:
        member = activation.group(4) or ("up_filter" if activation.group(5) == "upsample" else "down_filter")
        return f"generator.residuals.{activation.group(1)}.activations.{activation.group(2)}.{member}"
    post_activation = re.fullmatch(
        r"dec\.activation_post\.(act\.(alpha|beta)|(upsample|downsample)\.filter_repeated)", name)
    if post_activation:
        member = post_activation.group(2) or ("up_filter" if post_activation.group(3) == "upsample" else "down_filter")
        return f"generator.post_activation.{member}"

    text_block = re.fullmatch(
        r"cfm\.estimator\.text_embed\.text_blocks\.(\d+)\."
        r"(dwconv|norm|pwconv1|pwconv2|grn)\.(.+)", name)
    if text_block:
        member = {"dwconv": "depthwise", "norm": "norm", "pwconv1": "pointwise_in",
                  "pwconv2": "pointwise_out", "grn": "grn"}[text_block.group(2)]
        suffix = text_block.group(3)
        if member == "grn":
            return f"estimator.text_blocks.{text_block.group(1)}.grn_{suffix}"
        return f"estimator.text_blocks.{text_block.group(1)}.{member}.{suffix}"

    dit = re.fullmatch(r"cfm\.estimator\.transformer_blocks\.(\d+)\.(.+)", name)
    if dit:
        rest = dit.group(2)
        replacements = (
            ("attn_norm.linear.", "attn_norm.linear."),
            ("attn.to_q.", "attn.q_proj."), ("attn.to_k.", "attn.k_proj."),
            ("attn.to_v.", "attn.v_proj."), ("attn.to_out.0.", "attn.out_proj."),
            ("ff.ff.0.0.", "ff.w1."), ("ff.ff.2.", "ff.w2."),
        )
        for source, target in replacements:
            if rest.startswith(source):
                return f"estimator.transformer_blocks.{dit.group(1)}.{target}{rest[len(source):]}"

    if name.startswith(("flow.", "wns1.")):
        return name
    return None


def map_vits_key(pt_key: str, version: str) -> Optional[str]:
    """Map a PyTorch VITS key to the canonical C++ Module path."""
    clean = pt_key
    for prefix in ("model.", "generator.", "net_g.", "vits.", "net."):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]

    known_prefixes = (
        "enc_p.", "dec.", "flow.", "ref_enc.",
        "ssl_proj.", "quantizer.", "enc_q.",
        "sv_emb.", "ge_to512.", "prelu.",
        "cfm.", "wns1.", "linear_mel.", "bridge.",
    )
    if any(clean.startswith(p) for p in known_prefixes):
        return canonicalize_vits_name(clean, version)
    return None


# ============================================================================
# Main Conversions
# ============================================================================

def convert_t2s(src_path: str, dst_path: str, opt_version: Optional[str] = None,
                 opt_heads: Optional[int] = None, opt_layers: Optional[int] = None,
                 target_type: str = "F16",
                 policy: Optional[QuantizationPolicy] = None) -> None:
    print(f"\nConverting T2S Autoregressive GPT...")
    sd, checkpoint = load_checkpoint_with_metadata(src_path)

    # Detect parameters
    det_layers, det_dim = inspect_t2s_topology(sd)
    if opt_version is None:
        raise ValueError("T2S conversion requires an explicit --version; checkpoint weights do not identify the paired model family")
    version = normalize_model_version(opt_version)
    n_layers = resolve_checkpoint_int(checkpoint, ("config", "model", "n_layer"), opt_layers, "n-layers")
    n_heads = resolve_checkpoint_int(checkpoint, ("config", "model", "head"), opt_heads, "n-heads")
    hidden_dim = det_dim
    config_hidden_dim = checkpoint_config_value(checkpoint, "config", "model", "hidden_dim")
    if n_layers != det_layers:
        raise ValueError(f"Checkpoint declares {n_layers} T2S layers but tensors contain {det_layers}")
    if config_hidden_dim is not None and int(config_hidden_dim) != hidden_dim:
        raise ValueError(
            f"Checkpoint declares hidden_dim={config_hidden_dim} but embedding tensor uses {hidden_dim}"
        )
    if hidden_dim % n_heads != 0:
        raise ValueError(f"T2S hidden_dim={hidden_dim} is not divisible by n_heads={n_heads}")

    print(f"  Configuration Detected/Selected:")
    print(f"    Version:           {version}")
    print(f"    Layers (n_layers): {n_layers}")
    print(f"    Heads (n_heads):   {n_heads}")
    print(f"    Hidden Dimension:  {hidden_dim}")

    schema = load_cpp_schema("t2s", (n_layers, n_heads, hidden_dim))
    writer = ModelArtifact(dst_path, "gpt_sovits_t2s", schema, target_type, policy)
    writer.add_string("general.name", f"GPT-SoVITS T2S ({version})")
    writer.add_string("gpt_sovits.version", version)
    writer.add_uint32("gpt_sovits.t2s.family", t2s_family_for_version(version))
    writer.add_uint32("attention.head_count", n_heads)
    writer.add_uint32("gpt_sovits.t2s.n_layers", n_layers)
    writer.add_uint32("gpt_sovits.t2s.hidden_dim", hidden_dim)

    mapped_count = 0
    for key in sorted(sd.keys()):
        gguf_name = map_t2s_key(key)
        if gguf_name is None:
            continue

        t = sd[key]

        if gguf_name == "__SPLIT_QKV__":
            m = re.match(r"(?:model\.)?h\.layers\.(\d+)\.self_attn\.in_proj_weight", key)
            if not m:
                continue
            layer = m.group(1)
            hidden = t.shape[1]
            q_w, k_w, v_w = t[:hidden], t[hidden:2*hidden], t[2*hidden:3*hidden]
            for suffix, tw in [("q", q_w), ("k", k_w), ("v", v_w)]:
                name = f"decoder.layers.{layer}.self_attn.{suffix}_proj.weight"
                arr = weight_array(tw, target_type)
                writer.parameter(name, arr)
                mapped_count += 1
            continue

        if gguf_name == "__SPLIT_QKV_BIAS__":
            m = re.match(r"(?:model\.)?h\.layers\.(\d+)\.self_attn\.in_proj_bias", key)
            if not m:
                continue
            layer = m.group(1)
            hidden = t.shape[0] // 3
            q_b, k_b, v_b = t[:hidden], t[hidden:2*hidden], t[2*hidden:3*hidden]
            for suffix, tb in [("q", q_b), ("k", k_b), ("v", v_b)]:
                name = f"decoder.layers.{layer}.self_attn.{suffix}_proj.bias"
                arr = tensor_to_fp32(tb)
                writer.parameter(name, arr)
                mapped_count += 1
            continue

        # Alpha scalar (f32)
        if gguf_name.endswith(".alpha"):
            if t.ndim == 0:
                t = t.unsqueeze(0)
            arr = tensor_to_fp32(t)
            writer.parameter(gguf_name, arr)
        # Scalar/vector parameters stay F32; matrix weights are at least F16.
        elif t.ndim <= 1 or gguf_name.lower().endswith(".bias"):
            arr = tensor_to_fp32(t)
            writer.parameter(gguf_name, arr)
        else:
            arr = weight_array(t, target_type)
            writer.parameter(gguf_name, arr)
        mapped_count += 1

    print(f"  Writing GGUF output with {mapped_count} tensors...")
    writer.write()
    print(f"  ✓ Saved T2S GGUF to: {dst_path}")


def convert_vits(src_dir_or_files: str, dst_path: str, opt_version: Optional[str] = None,
                 opt_heads: Optional[int] = None, target_type: str = "F16",
                 policy: Optional[QuantizationPolicy] = None) -> None:
    print(f"\nConverting VITS (s2D + s2G merged)...")
    
    # Locate s2D and s2G checkpoints
    if opt_version is None:
        raise ValueError("VITS conversion requires an explicit --version")
    version = normalize_model_version(opt_version)
    parts = src_dir_or_files.split(",")
    vocoder_path = None
    if len(parts) == 2 and version in ("v1", "v2", "v2Pro", "v2ProPlus"):
        s2d_path, s2g_path = parts[0].strip(), parts[1].strip()
    elif len(parts) == 2 and version in ("v3", "v4", "v5dev", "v5turbo"):
        s2d_path = None
        s2g_path, vocoder_path = parts[0].strip(), parts[1].strip()
    else:
        raise ValueError("Pass 's2D.pth,s2G.pth' for classic VITS or 's2G.pth,vocoder' for V3/V4/V5")

    sd_d = load_checkpoint(s2d_path) if s2d_path else {}
    sd_g, s2g_checkpoint = load_checkpoint_with_metadata(s2g_path)
    
    # Merge checkpoints (s2G generator overrides s2D if duplicates exist)
    merged_sd = {**sd_d, **sd_g}
    if vocoder_path:
        vocoder_sd = load_checkpoint(vocoder_path)
        merged_sd.update({f"dec.{key}": value for key, value in vocoder_sd.items()})
        print(f"  Merged vocoder ({len(vocoder_sd)} keys) from {vocoder_path}.")
    print(f"  Merged s2D ({len(sd_d)} keys) + s2G ({len(sd_g)} keys) -> Total {len(merged_sd)} keys.")

    n_heads = resolve_checkpoint_int(
        s2g_checkpoint, ("config", "model", "n_heads"), opt_heads, "n-heads"
    )
    hidden_dim = inspect_vits_hidden_dim(merged_sd)

    print(f"  Configuration Detected/Selected:")
    print(f"    Version:           {version}")
    print(f"    Encoder Heads:     {n_heads}")
    print(f"    Hidden Dimension:  {hidden_dim}")

    # Fold Weight Normalization parameters (.weight_g & .weight_v -> .weight)
    print("  Folding Weight Normalization layers...")
    folded_count = fold_weight_norm_parameters(merged_sd)
    print(f"    Folded {folded_count} WeightNorm tensors.")
    snake_count = exponentiate_snake_parameters(merged_sd) if version == "v3" else 0
    if snake_count:
        print(f"    Materialized {snake_count} SnakeBeta tensors from log-space.")
    filter_count = materialize_alias_free_filters(merged_sd) if version == "v3" else 0
    if filter_count:
        print(f"    Materialized {filter_count} alias-free filters.")

    mapped_names = {name for key in merged_sd if (name := map_vits_key(key, version)) is not None}
    required_names = {
        "semantic.text_embedding.weight",
        "reference_encoder.spectral0.weight",
        "generator.pre.weight",
        "generator.post.weight",
    }
    if version in ("v3", "v4", "v5dev", "v5turbo"):
        required_names.add("estimator.input_projection.weight")
    missing = sorted(required_names - mapped_names)
    for index in range(len(VITS_ARTIFACT_CONTRACTS[version]["upsample_rates"])):
        if f"generator.upsample.{index}.weight" not in mapped_names:
            missing.append(f"generator.upsample.{index}.weight")
    if missing:
        raise ValueError(f"VITS source artifacts are incomplete; missing tensors: {', '.join(missing)}")

    schema = load_cpp_schema("vits", (version,))
    writer = ModelArtifact(dst_path, "gpt_sovits_vits", schema, target_type, policy)
    writer.add_string("general.name", f"GPT-SoVITS VITS ({version})")
    writer.add_string("gpt_sovits.version", version)
    writer.add_uint32("gpt_sovits.vits.n_heads", n_heads)
    writer.add_uint32("gpt_sovits.vits.hidden_dim", hidden_dim)
    write_vits_artifact_contract(writer, version)
    
    # Crucial Metadata: Tells C++ that Conv1D weights are stored in GGML format directly [k, ic, oc]
    # The common artifact writer records NumPy dimensions using GGUF tensor order.
    writer.add_bool("gpt_sovits.vits.pre_transposed", True)

    mapped_count = 0
    for key in sorted(merged_sd.keys()):
        gguf_name = map_vits_key(key, version)
        if gguf_name is None:
            continue

        t = merged_sd[key]
        is_f32 = (gguf_name.lower().endswith(".bias") or t.ndim <= 1)

        if is_f32:
            arr = tensor_to_fp32(t)
            writer.parameter(gguf_name, arr)
        else:
            arr = weight_array(t, target_type)
            writer.parameter(gguf_name, arr)
        mapped_count += 1

    print(f"  Writing GGUF output with {mapped_count} tensors...")
    writer.write()
    validate_vits_gguf(dst_path, version)
    print(f"  ✓ Saved VITS GGUF to: {dst_path}")


def convert_speaker_encoder(
    src_path: str,
    dst_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> None:
    print("\nConverting ERes2NetV2 speaker encoder...")
    state_dict = load_checkpoint(src_path)
    schema = load_cpp_schema("speaker_encoder")
    writer = ModelArtifact(
        dst_path, "gpt_sovits_eres2net_v2", schema, target_type, policy)
    writer.add_string("general.name", "GPT-SoVITS ERes2NetV2 Speaker Encoder")
    writer.add_string("tts.artifact.kind", "speaker-encoder")
    writer.add_uint32("tts.audio.input_sample_rate", 16000)
    writer.add_uint32("tts.audio.mel_bins", 80)
    writer.add_uint32("tts.speaker_embedding.dimension", 20480)
    writer.add_bool("tts.speaker_encoder.batch_norm_folded", True)

    mapped = 0
    for conv_name, batch_norm_name, canonical_name in speaker_encoder_convolutions(state_dict):
        weight, bias = fold_conv_batch_norm(state_dict, conv_name, batch_norm_name)
        writer.parameter(canonical_name + ".weight", weight_array(weight, target_type))
        writer.parameter(canonical_name + ".bias", tensor_to_fp32(bias))
        mapped += 2
    writer.write()
    validate_artifact(
        dst_path,
        ArtifactContract.create(
            metadata={
                "tts.artifact.kind", "tts.audio.input_sample_rate",
                "tts.audio.mel_bins", "tts.speaker_embedding.dimension",
            },
            tensors={
                "input.weight", "stage4.blocks.2.output.weight",
                "output_fusion.second.bias",
            },
        ),
    )
    print(f"  ✓ Saved ERes2NetV2 GGUF with {mapped} tensors to: {dst_path}")


def convert_bert(src_path: str, dst_path: str, opt_version: Optional[str] = None,
                 opt_heads: Optional[int] = None, target_type: str = "F16",
                 policy: Optional[QuantizationPolicy] = None) -> None:
    print(f"\nConverting Chinese RoBERTa BERT...")
    sd = load_checkpoint(src_path)

    # Detect heads
    is_bert_large = any("encoder.layer.23" in k for k in sd.keys()) or "large" in src_path.lower()
    n_heads = opt_heads or (16 if is_bert_large else 8)
    version = opt_version or "v2"

    print(f"  Configuration Detected/Selected:")
    print(f"    Version:     {version}")
    print(f"    Heads:       {n_heads}")

    writer = ModelArtifact(
        dst_path, "gpt_sovits_bert", load_cpp_schema("bert"), target_type, policy)
    writer.add_string("general.name", f"GPT-SoVITS BERT ({version})")
    writer.add_string("gpt_sovits.version", version)
    writer.add_uint32("attention.head_count", n_heads)

    mapped_count = 0
    for key in sorted(sd.keys()):
        canonical_name = map_bert_key(key)
        if canonical_name is None:
            continue
        t = sd[key]
        if t.ndim <= 1 or canonical_name.lower().endswith(".bias"):
            arr = tensor_to_fp32(t)
            writer.parameter(canonical_name, arr)
        else:
            arr = weight_array(t, target_type)
            writer.parameter(canonical_name, arr)
        mapped_count += 1

    print(f"  Writing GGUF output with {mapped_count} tensors...")
    writer.write()
    print(f"  ✓ Saved BERT GGUF to: {dst_path}")


def convert_hubert(src_path: str, dst_path: str, opt_version: Optional[str] = None,
                   target_type: str = "F16",
                   policy: Optional[QuantizationPolicy] = None) -> None:
    print(f"\nConverting Chinese HuBERT Speech Extractor...")
    sd = load_checkpoint(src_path)
    folded_count = fold_weight_norm_parameters(sd)
    version = opt_version or "v2"

    print(f"  Configuration Detected/Selected:")
    print(f"    Version:     {version}")
    print(f"    Folded WeightNorm tensors: {folded_count}")

    writer = ModelArtifact(
        dst_path, "gpt_sovits_hubert", load_cpp_schema("hubert"), target_type, policy)
    writer.add_string("general.name", f"GPT-SoVITS HuBERT ({version})")
    writer.add_string("gpt_sovits.version", version)

    mapped_count = 0
    for key in sorted(sd.keys()):
        canonical_name = map_hubert_key(key)
        if canonical_name is None:
            continue
        t = sd[key]
        if t.ndim <= 1 or canonical_name.lower().endswith(".bias"):
            arr = tensor_to_fp32(t)
            writer.parameter(canonical_name, arr)
        else:
            arr = weight_array(t, target_type)
            writer.parameter(canonical_name, arr)
        mapped_count += 1

    print(f"  Writing GGUF output with {mapped_count} tensors...")
    writer.write()
    print(f"  ✓ Saved HuBERT GGUF to: {dst_path}")


def convert_g2p_en(src_path: str, dst_path: str, target_type: str = "F16",
                   policy: Optional[QuantizationPolicy] = None) -> None:
    print(f"\nConverting g2p_en English G2P GRU...")
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    with np.load(src_path) as data:
        hidden_dim = int(data["enc_emb"].shape[1])
        writer = ModelArtifact(
            dst_path, "gpt_sovits_g2p_en", load_cpp_schema("g2p_en"), target_type, policy)
        writer.add_string("general.name", "GPT-SoVITS English G2P (g2p_en)")
        writer.add_uint32("g2p_en.hidden_dim", hidden_dim)
        writer.add_uint32("g2p_en.max_decode_steps", 20)

        mapped_count = 0
        for key in sorted(data.files):
            canonical_name = map_g2p_en_key(key)
            if canonical_name is None:
                continue
            arr = data[key]
            if arr.ndim <= 1 or canonical_name.lower().endswith(".bias"):
                writer.parameter(canonical_name, np.asarray(arr, dtype=np.float32))
            else:
                writer.parameter(canonical_name, np.asarray(arr, dtype=np.float16))
            mapped_count += 1

        print(f"  Writing GGUF output with {mapped_count} tensors (hidden_dim={hidden_dim})...")
        writer.write()
    print(f"  ✓ Saved g2p_en GGUF to: {dst_path}")


def convert_g2pw(src_path: str, dst_path: str, target_type: str = "Q4_0",
                 policy: Optional[QuantizationPolicy] = None) -> None:
    print(f"\nConverting Chinese G2PW ONNX (with lossless sparse descriptor compression)...")
    model_dir = Path(src_path).resolve().parent
    poly_path = model_dir / "POLYPHONIC_CHARS.txt"
    b2p_path = model_dir / "bopomofo_to_pinyin_wo_tune_dict.json"
    if not poly_path.is_file() or not b2p_path.is_file():
        raise FileNotFoundError(
            f"G2PW conversion requires POLYPHONIC_CHARS.txt and bopomofo_to_pinyin_wo_tune_dict.json next to {src_path}")

    poly_chars = [
        (parts[0], parts[1])
        for line in poly_path.read_text(encoding="utf-8").strip().splitlines()
        if len(parts := line.split("\t")) >= 2
    ]
    b2p = json.loads(b2p_path.read_text(encoding="utf-8"))

    state = extract_g2pw_state_dict(src_path)
    num_pos = int(state["pos_classifier.bias"].shape[0])
    sparse = build_g2pw_sparse_descriptors(
        poly_chars,
        b2p,
        state.pop("descriptor_bias.weight"),
        state.pop("char_descriptor.weight"),
        state.pop("second_order_descriptor.weight"),
        num_pos=num_pos,
    )
    state["descriptor_weights"] = sparse["descriptor_weights"]

    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    writer = ModelArtifact(
        dst_path, "gpt_sovits_g2pw", load_cpp_schema("g2pw"), target_type, policy)
    writer.add_string("general.name", "GPT-SoVITS Chinese G2PW")
    writer.add_uint32("attention.head_count", 12)
    writer.add_uint32("g2pw.n_layers", 12)
    writer.add_uint32("g2pw.hidden_dim", int(state["word_embeddings.weight"].shape[1]))
    writer.add_uint32("g2pw.num_pos", num_pos)
    writer.add_array("g2pw.polyphonic_chars", sparse["polyphonic_chars"])
    writer.add_array("g2pw.phoneme_labels", sparse["phoneme_labels"])
    writer.add_array("g2pw.char_offsets", sparse["char_offsets"].tolist())
    writer.add_array("g2pw.pair_phoneme_ids", sparse["pair_phoneme_ids"].tolist())

    mapped_count = 0
    for canonical_name in sorted(state.keys()):
        arr = state[canonical_name]
        if canonical_name == "descriptor_weights" or arr.ndim <= 1 or canonical_name.lower().endswith(".bias"):
            writer.parameter(canonical_name, np.asarray(arr, dtype=np.float32))
        else:
            writer.parameter(canonical_name, np.asarray(arr, dtype=np.float16))
        mapped_count += 1

    print(f"  Sparse descriptors: {len(sparse['polyphonic_chars'])} chars, "
          f"{len(sparse['pair_phoneme_ids'])} pairs -> {sparse['descriptor_weights'].nbytes / 1024:.1f} KB FP32")
    print(f"  Writing GGUF output with {mapped_count} tensors (target={target_type})...")
    writer.write()
    print(f"  ✓ Saved G2PW GGUF to: {dst_path}")


# ============================================================================
# Main Entry Point
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Unified GPT-SoVITS Conversion & Quantization Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert a V3 T2S checkpoint (version is an explicit model-package contract)
  python process.py --model-type t2s --version v3 --src s1v3.ckpt --output t2s_v3_fp16.gguf

  # Convert classic VITS from an explicit s2D/s2G pair (defaults to FP16)
  python process.py --model-type vits --version v2 --src s2D.pth,s2G.pth --output vits_v2_fp16.gguf

  # Convert V3 from explicit s2G and BigVGAN artifacts
  python process.py --model-type vits --version v3 --src s2Gv3.pth,bigvgan_generator.pt --output vits_v3_fp16.gguf

  # Convert and quantize BERT model to Q4_0 (highly recommended)
  python process.py --model-type bert --src pytorch_model.bin --output bert_q4_0.gguf --quantize Q4_0
"""
    )
    
    parser.add_argument("--model-type", required=True,
                        choices=["t2s", "vits", "bert", "hubert", "speaker_encoder", "g2p_en", "g2pw"],
                        help="The type of model to process.")
    parser.add_argument("--src", required=True,
                        help="Explicit source artifacts: classic VITS uses 's2D.pth,s2G.pth'; V3/V4/V5 use 's2G.pth,vocoder'.")
    parser.add_argument("--output", required=True,
                        help="Path to save the final GGUF file.")
    parser.add_argument("--quantize", choices=sorted(SUPPORTED_TARGETS), default="F16",
                        help="Target precision/quantization (default: F16).")
    parser.add_argument("--quant-policy", default=None,
                        help="Optional machine-independent JSON precision policy.")
    parser.add_argument("--version", choices=["v1", "v2", "v2Pro", "v2ProPlus", "v3", "v4", "v5dev", "v5turbo"], default=None,
                        help="Exact model version. Required for T2S conversion.")
    parser.add_argument("--n-heads", type=int, default=None,
                        help="Attention head override; normally read from checkpoint config.")
    parser.add_argument("--n-layers", type=int, default=None,
                        help="Explicit T2S layer count; by default it is read from checkpoint tensors.")
    
    args = parser.parse_args()

    if args.model_type in ("t2s", "vits") and args.version is None:
        parser.error("--version is required for T2S and VITS conversion")

    policy_path = args.quant_policy
    if args.quantize.upper() in ("Q5_K_M", "Q4_K_M", "Q4_K", "Q4_0") and not policy_path:
        bundled_policies = {
            "speaker_encoder": "speaker_encoder_q5_k_m.json",
            "t2s": "t2s_q4.json",
            "hubert": "hubert_q4.json",
            "bert": "bert_q4.json",
            "vits": "vits_cfm_q4.json" if args.version in ("v3", "v4", "v5dev", "v5turbo") else "vits_classic_q5_k_m.json",
        }
        policy_filename = bundled_policies.get(args.model_type)
        if policy_filename:
            candidate = Path(__file__).with_name(policy_filename)
            if candidate.is_file():
                policy_path = str(candidate)
                print(f"  Using bundled Q4 quality policy: {policy_path}")
    policy = QuantizationPolicy.from_file(policy_path, args.quantize) \
        if policy_path else None

    if args.model_type == "t2s":
        convert_t2s(
            args.src, args.output, args.version, args.n_heads, args.n_layers,
            args.quantize, policy)
    elif args.model_type == "bert":
        convert_bert(
            args.src, args.output, args.version, args.n_heads,
            args.quantize, policy)
    elif args.model_type == "hubert":
        convert_hubert(
            args.src, args.output, args.version,
            args.quantize, policy)
    elif args.model_type == "speaker_encoder":
        convert_speaker_encoder(
            args.src, args.output,
            args.quantize, policy)
    elif args.model_type == "g2p_en":
        convert_g2p_en(
            args.src, args.output,
            args.quantize, policy)
    elif args.model_type == "g2pw":
        convert_g2pw(
            args.src, args.output,
            args.quantize, policy)
    else:
        convert_vits(
            args.src, args.output, args.version, args.n_heads,
            args.quantize, policy)

    print(f"\n✓ Finished processing. Output saved to: {args.output}\n")


if __name__ == "__main__":
    main()
