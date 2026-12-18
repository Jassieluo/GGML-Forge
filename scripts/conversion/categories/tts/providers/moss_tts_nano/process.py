#!/usr/bin/env python3
"""GGUF exporter for MOSS-TTS-Nano-100M LM & MOSS-Audio-Tokenizer-Nano."""

import argparse
from pathlib import Path
import re
import shutil
import sys
from typing import Dict, Optional

import numpy as np
import torch
from safetensors import safe_open

ROOT_DIR = Path(__file__).resolve().parents[6]
sys.path.insert(1, str(ROOT_DIR / "gguf-py"))
sys.path.insert(1, str(ROOT_DIR / "scripts"))

from conversion.common.model import ModelArtifact
from conversion.common.quantization import QuantizationPolicy, SUPPORTED_TARGETS
from conversion.common.schema_tool import load_cpp_schema


def _fold_weight_norm_tensors(sd: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Fold PyTorch parametrized weight_norm (Conv1d k=1) into 2D Linear weights."""
    out: Dict[str, np.ndarray] = {}
    orig0_suffix = ".parametrizations.weight.original0"
    orig1_suffix = ".parametrizations.weight.original1"

    handled = set()
    for k in sorted(sd.keys()):
        if not k.endswith(orig0_suffix):
            continue
        base = k[: -len(orig0_suffix)]
        k1 = base + orig1_suffix
        if k1 not in sd:
            raise KeyError(f"Missing paired weight_norm original1 for {k}")
        g = sd[k].astype(np.float32)
        v = sd[k1].astype(np.float32)
        # PyTorch Conv1d weight_norm normalizes over dims (1, 2) per output channel dim 0
        norm = np.sqrt(np.maximum(1e-12, np.sum(v * v, axis=tuple(range(1, v.ndim)), keepdims=True)))
        w = (g * (v / norm))
        if w.ndim == 3 and w.shape[2] == 1:
            w = w[:, :, 0]
        out[base + ".weight"] = w
        handled.add(k)
        handled.add(k1)

    for k, arr in sd.items():
        if k in handled:
            continue
        out[k] = arr.astype(np.float32, copy=False)
    return out


_TRANS_RE = re.compile(
    r"^(encoder|decoder)\.(1|3|5|7)\.transformer\.layers\.(\d+)\.(.+)$"
)
_IO_PROJ_RE = re.compile(r"^(encoder|decoder)\.(1|3|5|7)\.(input_proj|output_proj)\.weight$")
_RLFQ_STAGE_RE = re.compile(r"^quantizer\.quantizers\.(\d+)\.(.+)$")


def _map_audio_tokenizer_key(key: str) -> Optional[str]:
    m = _IO_PROJ_RE.match(key)
    if m:
        side = "enc" if m.group(1) == "encoder" else "dec"
        stage = m.group(2)
        proj = "in_proj" if m.group(3) == "input_proj" else "out_proj"
        return f"{side}{stage}.{proj}.weight"

    m = _TRANS_RE.match(key)
    if m:
        side = "enc" if m.group(1) == "encoder" else "dec"
        stage, layer, tail = m.group(2), m.group(3), m.group(4)
        tail_map = {
            "norm1.weight": "n1.weight",
            "norm1.bias": "n1.bias",
            "norm2.weight": "n2.weight",
            "norm2.bias": "n2.bias",
            "self_attn.in_proj.weight": "in_proj.weight",
            "self_attn.out_proj.weight": "out_proj.weight",
            "layer_scale_1.scale": "ls1.scale",
            "layer_scale_2.scale": "ls2.scale",
            "ffn.0.weight": "ffn0.weight",
            "ffn.2.weight": "ffn2.weight",
        }
        mapped_tail = tail_map.get(tail)
        if mapped_tail is None:
            raise KeyError(f"Unmapped audio tokenizer layer suffix: {key}")
        return f"{side}{stage}.l.{layer}.{mapped_tail}"

    if key == "quantizer.input_proj.weight":
        return "q.in.weight"
    if key == "quantizer.input_proj.bias":
        return "q.in.bias"
    if key == "quantizer.output_proj.weight":
        return "q.out.weight"
    if key == "quantizer.output_proj.bias":
        return "q.out.bias"

    m = _RLFQ_STAGE_RE.match(key)
    if m:
        idx, tail = m.group(1), m.group(2)
        stage_map = {
            "in_proj.weight": "in.weight",
            "in_proj.bias": "in.bias",
            "out_proj.weight": "out.weight",
            "out_proj.bias": "out.bias",
            "codebook.weight": "cb",
        }
        mapped_tail = stage_map.get(tail)
        if mapped_tail is None:
            raise KeyError(f"Unmapped RLFQ suffix: {key}")
        return f"q.q.{idx}.{mapped_tail}"

    raise KeyError(f"Unmapped MOSS-Audio-Tokenizer-Nano key: {key}")


def convert_audio_tokenizer(
    src_dir: Path,
    dst_path: str,
    target_type: str,
    policy: Optional[QuantizationPolicy],
) -> None:
    st_path = src_dir / "model-00001-of-00001.safetensors"
    raw_sd: Dict[str, np.ndarray] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            raw_sd[k] = f.get_tensor(k).float().numpy()

    fused = _fold_weight_norm_tensors(raw_sd)
    schema = load_cpp_schema("moss_audio_tokenizer_nano")
    artifact = ModelArtifact(
        dst_path,
        "moss_audio_tokenizer_nano",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", "MOSS-Audio-Tokenizer-Nano")
    artifact.add_uint32("moss_audio.sample_rate", 48000)
    artifact.add_uint32("moss_audio.downsample_rate", 3840)
    artifact.add_uint32("moss_audio.channels", 2)
    artifact.add_uint32("moss_audio.n_vq", 16)
    artifact.add_uint32("moss_audio.codebook_size", 1024)
    artifact.add_uint32("moss_audio.codebook_dim", 8)
    artifact.add_uint32("moss_audio.rvq_dim", 512)
    artifact.add_uint32("moss_audio.code_dim", 768)
    artifact.add_float32("moss_audio.rope_theta", 10000.0)

    exported = 0
    for k in sorted(fused.keys()):
        mapped = _map_audio_tokenizer_key(k)
        if mapped is None:
            continue
        artifact.parameter(mapped, fused[k].astype(np.float32, copy=False))
        exported += 1

    print(f"Converting MOSS-Audio-Tokenizer-Nano ({exported} tensors, target={target_type}) -> {dst_path}")
    artifact.write()


_GPT2_BLOCK_RE = re.compile(r"^(transformer|local_transformer)\.h\.(\d+)\.(.+)$")
_AUDIO_EMB_RE = re.compile(r"^audio_embeddings\.(\d+)\.weight$")


def _map_lm_key(key: str) -> Optional[str]:
    # Tied heads are shared in C++ with wte / aemb
    if key == "text_lm_head.weight" or key.startswith("audio_lm_heads."):
        return None
    if key == "transformer.wte.weight":
        return "wte.weight"
    m = _AUDIO_EMB_RE.match(key)
    if m:
        return f"aemb.{m.group(1)}.weight"
    if key == "transformer.ln_f.weight":
        return "g_ln_f.weight"
    if key == "transformer.ln_f.bias":
        return "g_ln_f.bias"
    if key == "local_transformer.ln_f.weight":
        return "l_ln_f.weight"
    if key == "local_transformer.ln_f.bias":
        return "l_ln_f.bias"

    m = _GPT2_BLOCK_RE.match(key)
    if m:
        side = "g_h" if m.group(1) == "transformer" else "l_h"
        layer, tail = m.group(2), m.group(3)
        tail_map = {
            "ln_1.weight": "ln1.weight",
            "ln_1.bias": "ln1.bias",
            "ln_2.weight": "ln2.weight",
            "ln_2.bias": "ln2.bias",
            "attn.c_attn.weight": "attn.qkv.weight",
            "attn.c_attn.bias": "attn.qkv.bias",
            "attn.c_proj.weight": "attn.proj.weight",
            "attn.c_proj.bias": "attn.proj.bias",
            "mlp.fc_in.weight": "mlp.in.weight",
            "mlp.fc_in.bias": "mlp.in.bias",
            "mlp.fc_out.weight": "mlp.out.weight",
            "mlp.fc_out.bias": "mlp.out.bias",
        }
        mapped_tail = tail_map.get(tail)
        if mapped_tail is None:
            raise KeyError(f"Unmapped GPT-2 block suffix: {key}")
        return f"{side}.{layer}.{mapped_tail}"

    raise KeyError(f"Unmapped MOSS-TTS-Nano-100M LM key: {key}")


def convert_lm(
    src_dir: Path,
    dst_path: str,
    target_type: str,
    policy: Optional[QuantizationPolicy],
) -> None:
    pt_path = src_dir / "pytorch_model.bin"
    sd = torch.load(str(pt_path), map_location="cpu", weights_only=True)

    schema = load_cpp_schema("moss_tts_nano_lm")
    artifact = ModelArtifact(
        dst_path,
        "moss_tts_nano_lm",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", "MOSS-TTS-Nano-100M")
    artifact.add_uint32("moss_lm.hidden_size", 768)
    artifact.add_uint32("moss_lm.num_layers", 12)
    artifact.add_uint32("moss_lm.local_layers", 1)
    artifact.add_uint32("moss_lm.num_heads", 12)
    artifact.add_uint32("moss_lm.head_dim", 64)
    artifact.add_uint32("moss_lm.ffn_dim", 3072)
    artifact.add_uint32("moss_lm.vocab_size", 16384)
    artifact.add_uint32("moss_lm.n_vq", 16)
    artifact.add_uint32("moss_lm.audio_vocab_size", 1024)
    artifact.add_uint32("moss_lm.audio_pad_token_id", 1024)
    artifact.add_uint32("moss_lm.max_position_embeddings", 32768)
    artifact.add_float32("moss_lm.rope_base", 10000.0)
    artifact.add_float32("moss_lm.norm_eps", 1e-5)

    exported = 0
    for k in sorted(sd.keys()):
        mapped = _map_lm_key(k)
        if mapped is None:
            continue
        artifact.parameter(mapped, sd[k].float().numpy())
        exported += 1

    print(f"Converting MOSS-TTS-Nano LM ({exported} tensors, target={target_type}) -> {dst_path}")
    artifact.write()


def main() -> None:
    parser = argparse.ArgumentParser(description="MOSS-TTS-Nano GGUF Conversion & Quantization")
    parser.add_argument("--model-type", required=True, choices=["lm", "audio_tokenizer", "all"])
    parser.add_argument("--lm-src", default=r"D:\Weights\TTS\MOSS-TTS-Nano-100M")
    parser.add_argument("--codec-src", default=r"D:\Weights\TTS\MOSS-Audio-Tokenizer-Nano")
    parser.add_argument("--output", default=None, help="Output GGUF path (for single model conversion)")
    parser.add_argument("--out-dir", default=str(ROOT_DIR / "models" / "tts" / "moss_tts_nano"))
    parser.add_argument("--quantize", choices=sorted(SUPPORTED_TARGETS), default="Q6_K")
    parser.add_argument("--quant-policy", default=None)
    args = parser.parse_args()

    def load_lm_policy(qtype: str) -> Optional[QuantizationPolicy]:
        p = args.quant_policy
        if qtype.upper() == "Q6_K" and not p:
            default_p = Path(__file__).with_name("moss_lm_q6_k.json")
            if default_p.is_file():
                p = str(default_p)
                print(f"Using bundled LM quality policy: {p}")
        return QuantizationPolicy.from_file(p, qtype) if p else None

    if args.model_type == "lm":
        assert args.output, "--output required for --model-type lm"
        convert_lm(Path(args.lm_src), args.output, args.quantize, load_lm_policy(args.quantize))
    elif args.model_type == "audio_tokenizer":
        assert args.output, "--output required for --model-type audio_tokenizer"
        convert_audio_tokenizer(Path(args.codec_src), args.output, args.quantize, None)
    else:
        base = Path(args.out_dir)
        weights_dir = base / "weights"
        resources_dir = base / "resources"
        weights_dir.mkdir(parents=True, exist_ok=True)
        resources_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(Path(args.lm_src) / "tokenizer.model", resources_dir / "tokenizer.model")
        print(f"Copied tokenizer.model -> {resources_dir / 'tokenizer.model'}")

        convert_audio_tokenizer(
            Path(args.codec_src),
            str(weights_dir / "moss_audio_tokenizer_nano_f16.gguf"),
            "F16",
            None,
        )
        convert_lm(
            Path(args.lm_src),
            str(weights_dir / "moss_tts_nano_lm_f16.gguf"),
            "F16",
            None,
        )
        convert_lm(
            Path(args.lm_src),
            str(weights_dir / "moss_tts_nano_lm_q6_k.gguf"),
            "Q6_K",
            load_lm_policy("Q6_K"),
        )


if __name__ == "__main__":
    main()
