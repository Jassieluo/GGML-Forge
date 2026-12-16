#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3-TTS-12Hz Conversion & Quantization Script.

Supports:
  - --model-type talker: converts Talker (+ CodePredictor + optional SpeakerEncoder)
    from HF directory (`config.json` + `model.safetensors`) to GGUF (F16 or Q4_K_M).
  - --model-type speech_tokenizer: converts Speech Tokenizer 12Hz
    (`speech_tokenizer/config.json` + `speech_tokenizer/model.safetensors`) to F16 GGUF.
"""

import argparse
import json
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


def map_talker_key(name: str) -> str:
    name = name.replace(".input_layernorm.", ".in_norm.")
    name = name.replace(".post_attention_layernorm.", ".post_norm.")
    name = name.replace("talker.code_predictor.", "talker.cp.")
    name = name.replace(".small_to_mtp_projection.", ".mtp_proj.")
    return name


def map_tokenizer_key(name: str) -> str:
    name = name.replace(".input_layernorm.", ".in_norm.")
    name = name.replace(".post_attention_layernorm.", ".post_norm.")
    name = name.replace(".self_attn_layer_scale.", ".attn_scale.")
    name = name.replace(".mlp_layer_scale.", ".mlp_scale.")
    name = name.replace(".semantic_residual_vector_quantizer.", ".semantic_rvq.")
    name = name.replace(".acoustic_residual_vector_quantizer.", ".acoustic_rvq.")
    return name


def convert_talker(
    src_dir: Path,
    dst_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> None:
    cfg_path = src_dir / "config.json"
    weights_path = src_dir / "model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected config.json and model.safetensors in {src_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    t_cfg = cfg["talker_config"]
    cp_cfg = t_cfg["code_predictor_config"]
    spk_cfg = cfg.get("speaker_encoder_config", {})

    tts_model_type = str(cfg.get("tts_model_type", "base"))
    tts_model_size = str(cfg.get("tts_model_size", "1b7"))
    n_layers = int(t_cfg["num_hidden_layers"])
    hidden_size = int(t_cfg["hidden_size"])
    cp_hidden_size = int(cp_cfg["hidden_size"])

    has_speaker_encoder = False
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        keys = sorted(f.keys())
        has_speaker_encoder = any(k.startswith("speaker_encoder.") for k in keys)

    schema = load_cpp_schema(
        "qwen3_tts_talker",
        [n_layers, hidden_size, 1 if has_speaker_encoder else 0, cp_hidden_size],
    )
    artifact = ModelArtifact(
        dst_path,
        "qwen3_tts_talker",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", f"Qwen3-TTS-12Hz-{tts_model_size}-{tts_model_type}")
    artifact.add_string("qwen3_tts.model_type", tts_model_type)
    artifact.add_string("qwen3_tts.model_size", tts_model_size)
    artifact.add_bool("qwen3_tts.has_speaker_encoder", has_speaker_encoder)
    artifact.add_uint32("qwen3_tts.speaker_enc_dim", int(spk_cfg.get("enc_dim", 2048)))

    artifact.add_uint32("qwen3_tts.talker.hidden_size", hidden_size)
    artifact.add_uint32("qwen3_tts.talker.intermediate_size", int(t_cfg["intermediate_size"]))
    artifact.add_uint32("qwen3_tts.talker.num_hidden_layers", n_layers)
    artifact.add_uint32("qwen3_tts.talker.num_attention_heads", int(t_cfg["num_attention_heads"]))
    artifact.add_uint32("qwen3_tts.talker.num_key_value_heads", int(t_cfg["num_key_value_heads"]))
    artifact.add_uint32("qwen3_tts.talker.head_dim", int(t_cfg["head_dim"]))
    artifact.add_uint32("qwen3_tts.talker.vocab_size", int(t_cfg["vocab_size"]))
    artifact.add_uint32("qwen3_tts.talker.max_position_embeddings", int(t_cfg["max_position_embeddings"]))
    artifact.add_float32("qwen3_tts.talker.rms_norm_eps", float(t_cfg["rms_norm_eps"]))
    artifact.add_float32("qwen3_tts.talker.rope_theta", float(t_cfg["rope_theta"]))
    artifact.add_uint32("qwen3_tts.talker.text_hidden_size", int(t_cfg["text_hidden_size"]))
    artifact.add_uint32("qwen3_tts.talker.text_vocab_size", int(t_cfg["text_vocab_size"]))
    artifact.add_uint32("qwen3_tts.talker.num_code_groups", int(t_cfg["num_code_groups"]))

    artifact.add_uint32("qwen3_tts.cp.hidden_size", cp_hidden_size)
    artifact.add_uint32("qwen3_tts.cp.intermediate_size", int(cp_cfg["intermediate_size"]))
    artifact.add_uint32("qwen3_tts.cp.num_hidden_layers", int(cp_cfg["num_hidden_layers"]))
    artifact.add_uint32("qwen3_tts.cp.num_attention_heads", int(cp_cfg["num_attention_heads"]))
    artifact.add_uint32("qwen3_tts.cp.num_key_value_heads", int(cp_cfg["num_key_value_heads"]))
    artifact.add_uint32("qwen3_tts.cp.head_dim", int(cp_cfg["head_dim"]))
    artifact.add_uint32("qwen3_tts.cp.vocab_size", int(cp_cfg["vocab_size"]))
    artifact.add_uint32("qwen3_tts.cp.max_position_embeddings", int(cp_cfg["max_position_embeddings"]))
    artifact.add_float32("qwen3_tts.cp.rms_norm_eps", float(cp_cfg["rms_norm_eps"]))
    artifact.add_float32("qwen3_tts.cp.rope_theta", float(cp_cfg["rope_theta"]))

    artifact.add_uint32("qwen3_tts.tts_pad_token_id", int(cfg["tts_pad_token_id"]))
    artifact.add_uint32("qwen3_tts.tts_bos_token_id", int(cfg["tts_bos_token_id"]))
    artifact.add_uint32("qwen3_tts.tts_eos_token_id", int(cfg["tts_eos_token_id"]))
    artifact.add_uint32("qwen3_tts.codec_pad_id", int(t_cfg["codec_pad_id"]))
    artifact.add_uint32("qwen3_tts.codec_bos_id", int(t_cfg["codec_bos_id"]))
    artifact.add_uint32("qwen3_tts.codec_eos_token_id", int(t_cfg["codec_eos_token_id"]))
    artifact.add_uint32("qwen3_tts.codec_think_id", int(t_cfg["codec_think_id"]))
    artifact.add_uint32("qwen3_tts.codec_nothink_id", int(t_cfg["codec_nothink_id"]))
    artifact.add_uint32("qwen3_tts.codec_think_bos_id", int(t_cfg["codec_think_bos_id"]))
    artifact.add_uint32("qwen3_tts.codec_think_eos_id", int(t_cfg["codec_think_eos_id"]))

    lang_map = t_cfg.get("codec_language_id", {})
    if lang_map:
        artifact.add_array("qwen3_tts.language_names", list(lang_map.keys()))
        artifact.add_array("qwen3_tts.language_ids", [int(v) for v in lang_map.values()])

    spk_map = t_cfg.get("spk_id", {})
    dialect_map = t_cfg.get("spk_is_dialect", {})
    if spk_map:
        names = list(spk_map.keys())
        artifact.add_array("qwen3_tts.speaker_names", names)
        artifact.add_array("qwen3_tts.speaker_ids", [int(spk_map[n]) for n in names])
        artifact.add_array(
            "qwen3_tts.speaker_dialects",
            [str(dialect_map.get(n, "")) if dialect_map.get(n, False) else "" for n in names],
        )

    print(f"Converting Talker ({len(keys)} tensors, target={target_type}) -> {dst_path}")
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for k in keys:
            arr = _to_f32_numpy(f.get_tensor(k))
            artifact.parameter(map_talker_key(k), arr)

    artifact.write()
    print(f"Saved Talker GGUF: {dst_path}")


def convert_speech_tokenizer(
    src_dir: Path,
    dst_path: str,
    target_type: str = "F16",
    policy: Optional[QuantizationPolicy] = None,
) -> None:
    st_dir = src_dir / "speech_tokenizer" if (src_dir / "speech_tokenizer").is_dir() else src_dir
    cfg_path = st_dir / "config.json"
    weights_path = st_dir / "model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected config.json and model.safetensors in {st_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    dec_cfg = cfg["decoder_config"]
    enc_cfg = cfg["encoder_config"]
    enc_valid_q = int(cfg["encoder_valid_num_quantizers"])

    schema = load_cpp_schema("qwen3_tts_tokenizer")
    artifact = ModelArtifact(
        dst_path,
        "qwen3_tts_tokenizer",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", "Qwen3-TTS-Tokenizer-12Hz")
    artifact.add_uint32("qwen3_tts_tokenizer.input_sample_rate", int(cfg["input_sample_rate"]))
    artifact.add_uint32("qwen3_tts_tokenizer.output_sample_rate", int(cfg["output_sample_rate"]))
    artifact.add_uint32("qwen3_tts_tokenizer.decode_upsample_rate", int(cfg["decode_upsample_rate"]))
    artifact.add_uint32("qwen3_tts_tokenizer.encode_downsample_rate", int(cfg["encode_downsample_rate"]))

    artifact.add_uint32("qwen3_tts_tokenizer.decoder.num_quantizers", int(dec_cfg["num_quantizers"]))
    artifact.add_uint32("qwen3_tts_tokenizer.decoder.num_hidden_layers", int(dec_cfg["num_hidden_layers"]))
    artifact.add_uint32("qwen3_tts_tokenizer.decoder.num_attention_heads", int(dec_cfg["num_attention_heads"]))
    artifact.add_uint32("qwen3_tts_tokenizer.decoder.num_key_value_heads", int(dec_cfg["num_key_value_heads"]))
    artifact.add_uint32("qwen3_tts_tokenizer.decoder.head_dim", int(dec_cfg["head_dim"]))
    artifact.add_uint32("qwen3_tts_tokenizer.decoder.sliding_window", int(dec_cfg["sliding_window"]))
    artifact.add_float32("qwen3_tts_tokenizer.decoder.rms_norm_eps", float(dec_cfg["rms_norm_eps"]))
    artifact.add_float32("qwen3_tts_tokenizer.decoder.rope_theta", float(dec_cfg["rope_theta"]))

    artifact.add_uint32("qwen3_tts_tokenizer.encoder.valid_num_quantizers", enc_valid_q)
    artifact.add_uint32("qwen3_tts_tokenizer.encoder.num_hidden_layers", int(enc_cfg["num_hidden_layers"]))
    artifact.add_uint32("qwen3_tts_tokenizer.encoder.num_attention_heads", int(enc_cfg["num_attention_heads"]))
    artifact.add_uint32("qwen3_tts_tokenizer.encoder.num_key_value_heads", int(enc_cfg["num_key_value_heads"]))
    artifact.add_uint32("qwen3_tts_tokenizer.encoder.head_dim", int(enc_cfg["head_dim"]))
    artifact.add_uint32("qwen3_tts_tokenizer.encoder.sliding_window", int(enc_cfg["sliding_window"]))
    artifact.add_float32("qwen3_tts_tokenizer.encoder.norm_eps", float(enc_cfg["norm_eps"]))
    artifact.add_float32("qwen3_tts_tokenizer.encoder.rope_theta", float(enc_cfg["rope_theta"]))

    tensors: Dict[str, np.ndarray] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            tensors[k] = _to_f32_numpy(f.get_tensor(k))

    exported = 0
    for k in sorted(tensors.keys()):
        # Skip decoder unused input_proj and encoder unused output_proj / extra acoustic quantizers >= 15
        if k.startswith("decoder.quantizer.") and ".input_proj." in k:
            continue
        if k.startswith("encoder.quantizer.") and ".output_proj." in k:
            continue

        # Fold decoder EuclideanCodebook: embedding_sum / clamp(cluster_usage, 1e-5)
        if k.endswith("._codebook.cluster_usage") or k.endswith(".codebook.cluster_usage") or k.endswith(".codebook.initialized"):
            continue
        if k.endswith("._codebook.embedding_sum"):
            prefix = k[:-len(".embedding_sum")]
            usage = tensors[prefix + ".cluster_usage"]
            emb = tensors[k] / np.maximum(usage, 1e-5)[:, None]
            artifact.parameter(map_tokenizer_key(prefix + ".weight"), emb.astype(np.float32))
            exported += 1
            continue
        if k.endswith(".codebook.embed_sum"):
            prefix = k[:-len(".embed_sum")]
            # Keep only valid acoustic quantizer layers 0..(enc_valid_q - 2)
            if ".acoustic_residual_vector_quantizer.layers." in prefix:
                layer_idx = int(prefix.split(".layers.")[1].split(".")[0])
                if layer_idx >= (enc_valid_q - 1):
                    continue
            usage = tensors[prefix + ".cluster_usage"]
            emb = tensors[k] / np.maximum(usage, 1e-5)[:, None]
            artifact.parameter(map_tokenizer_key(prefix + ".weight"), emb.astype(np.float32))
            exported += 1
            continue

        # Pre-exponentiate SnakeBeta log(alpha) and log(beta) into linear domain
        if k.startswith("decoder.decoder.") and k.endswith(".alpha"):
            artifact.parameter(map_tokenizer_key(k), np.exp(tensors[k]).astype(np.float32))
            exported += 1
            continue
        if k.startswith("decoder.decoder.") and k.endswith(".beta"):
            artifact.parameter(map_tokenizer_key(k), (np.exp(tensors[k]) + 1e-9).astype(np.float32))
            exported += 1
            continue

        artifact.parameter(map_tokenizer_key(k), tensors[k])
        exported += 1

    print(f"Converting SpeechTokenizer ({exported} tensors, target={target_type}) -> {dst_path}")
    artifact.write()
    print(f"Saved SpeechTokenizer GGUF: {dst_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-TTS-12Hz GGUF Conversion & Quantization")
    parser.add_argument("--model-type", required=True, choices=["talker", "speech_tokenizer"])
    parser.add_argument("--src", required=True, help="HF Qwen3-TTS model directory")
    parser.add_argument("--output", required=True, help="Output GGUF path")
    parser.add_argument("--quantize", choices=sorted(SUPPORTED_TARGETS), default="F16")
    parser.add_argument("--quant-policy", default=None)
    args = parser.parse_args()

    policy_path = args.quant_policy
    if args.model_type == "talker" and args.quantize.upper() in ("Q4_K_M", "Q4_K", "Q4_0") and not policy_path:
        default_policy = Path(__file__).with_name("talker_q4.json")
        if default_policy.is_file():
            policy_path = str(default_policy)
            print(f"Using bundled quality policy: {policy_path}")

    policy = QuantizationPolicy.from_file(policy_path, args.quantize) if policy_path else None
    src_dir = Path(args.src)

    if args.model_type == "talker":
        convert_talker(src_dir, args.output, args.quantize, policy)
    else:
        convert_speech_tokenizer(src_dir, args.output, args.quantize, policy)


if __name__ == "__main__":
    main()
