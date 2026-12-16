#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IndexTTS-2.5 Conversion & Quantization Script.

Converts the 6 model components of IndexTTS-2.5 from upstream checkpoints to GGUF:
  - w2v_bert  : Wav2Vec2Bert (layers 0..16 only) + semantic_mean/std (Q4_K_M or F16)
  - campplus  : CAMPPlus speaker encoder with folded BatchNorm (F16)
  - gpt       : UnifiedVoice (Conformer+Perceiver+24L GPT-2+feat1/feat2) (Q4_K_M or F16)
  - codec     : EnhancedCodec decoder + VQ codebook (F16)
  - s2mel     : LengthRegulator + DiT + WaveNet CFM with folded weight_norm (F16)
  - bigvgan   : BigVGAN v2 22.05kHz with folded weight_norm & SnakeBeta exp(alpha/beta) (F16)
"""

import argparse
import gc
import subprocess
import sys
from pathlib import Path
from typing import Dict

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
from conversion.common.quantization import QuantizationPolicy
from conversion.common.schema_tool import load_cpp_schema


def _to_f32(t: torch.Tensor) -> np.ndarray:
    return np.ascontiguousarray(t.detach().to(dtype=torch.float32, device="cpu").numpy())


def _to_compact_fp(t: torch.Tensor) -> np.ndarray:
    if t.ndim >= 2:
        return np.ascontiguousarray(t.detach().to(dtype=torch.float16, device="cpu").numpy())
    return _to_f32(t)


def _fold_weight_norm(wg: torch.Tensor, wv: torch.Tensor) -> torch.Tensor:
    wv_f = wv.float()
    wg_f = wg.float()
    # weight_norm over dim=0 (dim=0 has magnitude per output channel)
    dims = tuple(range(1, wv_f.ndim))
    norm = torch.linalg.vector_norm(wv_f, dim=dims, keepdim=True).clamp_min(1e-12)
    return wv_f * (wg_f / norm)


def _fold_bn(w: torch.Tensor, bn_w: torch.Tensor, bn_b: torch.Tensor, mean: torch.Tensor, var: torch.Tensor, eps: float = 1e-5):
    scale = bn_w.float() / torch.sqrt(var.float() + eps)
    shift = bn_b.float() - mean.float() * scale
    view_shape = (-1,) + (1,) * (w.ndim - 1)
    w_folded = w.float() * scale.view(view_shape)
    return w_folded, shift


def _bn_affine(bn_w: torch.Tensor, bn_b: torch.Tensor, mean: torch.Tensor, var: torch.Tensor, eps: float = 1e-5):
    scale = bn_w.float() / torch.sqrt(var.float() + eps)
    shift = bn_b.float() - mean.float() * scale
    return scale, shift


def _export_artifact(
    arch: str,
    schema,
    params,
    out_path: Path,
    quantize: str = "F16",
    policy_path: Path = None,
    keep_f16_path: Path = None,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16_policy = QuantizationPolicy(
        "F16",
        rules=[
            {"name": "\\.(up_filter|down_filter|alpha|beta)$", "types": ["F32", "F16"]},
            {"name": "\\.(pbu|pbv)$", "types": ["F32", "F16"]},
            {"name": "^(sem_mean|sem_std|emo_spk_mat|emo_vec_mat|ep_lat|ec_pe)$", "types": ["F32", "F16"]},
        ],
        name=f"{arch}_f16",
    )

    if keep_f16_path is not None and quantize != "F16":
        keep_f16_path.parent.mkdir(parents=True, exist_ok=True)
        f16_artifact = ModelArtifact(
            str(keep_f16_path), arch, schema=schema, target_type="F16", policy=f16_policy
        )
        for name, arr in params:
            f16_artifact.parameter(name, arr)
        f16_artifact.write()

    target_type = quantize
    if target_type == "F16":
        policy = f16_policy
    elif policy_path is not None:
        policy = QuantizationPolicy.from_file(str(policy_path), target_type)
    else:
        policy = QuantizationPolicy(target_type)

    artifact = ModelArtifact(
        str(out_path), arch, schema=schema, target_type=target_type, policy=policy
    )
    for name, arr in params:
        artifact.parameter(name, arr)
    artifact.write()


def convert_w2v_bert(src_dir: Path, out_path: Path, quantize: str, keep_f16: Path = None) -> None:
    print(f"\n=== Converting Wav2Vec2Bert ({quantize}) ===")
    schema = load_cpp_schema("indextts_w2v_bert")
    params = []

    def add_p(name: str, t: torch.Tensor, force_f32: bool = False):
        params.append((name, _to_f32(t)))

    st_path = src_dir / "hf_cache" / "w2v-bert-2.0" / "model.safetensors"
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        add_p("fp_ln.weight", f.get_tensor("feature_projection.layer_norm.weight"))
        add_p("fp_ln.bias", f.get_tensor("feature_projection.layer_norm.bias"))
        add_p("fp_proj.weight", f.get_tensor("feature_projection.projection.weight"))
        add_p("fp_proj.bias", f.get_tensor("feature_projection.projection.bias"))

        for i in range(17):
            p = f"encoder.layers.{i}."
            dst = f"L.{i}."
            add_p(f"{dst}ffn1_ln.weight", f.get_tensor(f"{p}ffn1_layer_norm.weight"))
            add_p(f"{dst}ffn1_ln.bias", f.get_tensor(f"{p}ffn1_layer_norm.bias"))
            add_p(f"{dst}ffn1.inter.weight", f.get_tensor(f"{p}ffn1.intermediate_dense.weight"))
            add_p(f"{dst}ffn1.inter.bias", f.get_tensor(f"{p}ffn1.intermediate_dense.bias"))
            add_p(f"{dst}ffn1.out.weight", f.get_tensor(f"{p}ffn1.output_dense.weight"))
            add_p(f"{dst}ffn1.out.bias", f.get_tensor(f"{p}ffn1.output_dense.bias"))

            add_p(f"{dst}attn_ln.weight", f.get_tensor(f"{p}self_attn_layer_norm.weight"))
            add_p(f"{dst}attn_ln.bias", f.get_tensor(f"{p}self_attn_layer_norm.bias"))
            for k_src, k_dst in [("linear_q", "q"), ("linear_k", "k"), ("linear_v", "v"), ("linear_out", "out")]:
                add_p(f"{dst}attn.{k_dst}.weight", f.get_tensor(f"{p}self_attn.{k_src}.weight"))
                add_p(f"{dst}attn.{k_dst}.bias", f.get_tensor(f"{p}self_attn.{k_src}.bias"))
            add_p(f"{dst}attn.dist_emb", f.get_tensor(f"{p}self_attn.distance_embedding.weight"))

            add_p(f"{dst}conv.ln.weight", f.get_tensor(f"{p}conv_module.layer_norm.weight"))
            add_p(f"{dst}conv.ln.bias", f.get_tensor(f"{p}conv_module.layer_norm.bias"))
            add_p(f"{dst}conv.pw1.weight", f.get_tensor(f"{p}conv_module.pointwise_conv1.weight"))
            add_p(f"{dst}conv.dw.conv.weight", f.get_tensor(f"{p}conv_module.depthwise_conv.weight"))
            add_p(f"{dst}conv.dw_ln.weight", f.get_tensor(f"{p}conv_module.depthwise_layer_norm.weight"))
            add_p(f"{dst}conv.dw_ln.bias", f.get_tensor(f"{p}conv_module.depthwise_layer_norm.bias"))
            add_p(f"{dst}conv.pw2.weight", f.get_tensor(f"{p}conv_module.pointwise_conv2.weight"))

            add_p(f"{dst}ffn2_ln.weight", f.get_tensor(f"{p}ffn2_layer_norm.weight"))
            add_p(f"{dst}ffn2_ln.bias", f.get_tensor(f"{p}ffn2_layer_norm.bias"))
            add_p(f"{dst}ffn2.inter.weight", f.get_tensor(f"{p}ffn2.intermediate_dense.weight"))
            add_p(f"{dst}ffn2.inter.bias", f.get_tensor(f"{p}ffn2.intermediate_dense.bias"))
            add_p(f"{dst}ffn2.out.weight", f.get_tensor(f"{p}ffn2.output_dense.weight"))
            add_p(f"{dst}ffn2.out.bias", f.get_tensor(f"{p}ffn2.output_dense.bias"))

            add_p(f"{dst}final_ln.weight", f.get_tensor(f"{p}final_layer_norm.weight"))
            add_p(f"{dst}final_ln.bias", f.get_tensor(f"{p}final_layer_norm.bias"))

    stats = torch.load(src_dir / "wav2vec2bert_stats.pt", map_location="cpu", weights_only=False)
    add_p("sem_mean", stats["mean"], force_f32=True)
    add_p("sem_std", torch.sqrt(stats["var"].float()), force_f32=True)

    _export_artifact(
        "indextts_w2v_bert", schema, params, out_path, quantize=quantize,
        policy_path=_SCRIPT_DIR / "w2v_bert_q4.json", keep_f16_path=keep_f16,
    )


def convert_campplus(src_dir: Path, out_path: Path) -> None:
    print("\n=== Converting CAMPPlus (F16) ===")
    schema = load_cpp_schema("indextts_campplus")
    params = []
    sd = torch.load(src_dir / "hf_cache" / "campplus_cn_common.bin", map_location="cpu", weights_only=False)

    def add_p(name: str, t: torch.Tensor):
        params.append((name, _to_f32(t)))

    def fold_conv_bn(conv_w_key: str, bn_prefix: str, dst_prefix: str):
        w, b = _fold_bn(
            sd[conv_w_key], sd[f"{bn_prefix}.weight"], sd[f"{bn_prefix}.bias"],
            sd[f"{bn_prefix}.running_mean"], sd[f"{bn_prefix}.running_var"], eps=1e-5,
        )
        add_p(f"{dst_prefix}.weight", w)
        add_p(f"{dst_prefix}.bias", b)

    fold_conv_bn("head.conv1.weight", "head.bn1", "h_c1")
    for lname, hdst in [("layer1.0", "h_l1_0"), ("layer1.1", "h_l1_1"), ("layer2.0", "h_l2_0"), ("layer2.1", "h_l2_1")]:
        fold_conv_bn(f"head.{lname}.conv1.weight", f"head.{lname}.bn1", f"{hdst}.c1")
        fold_conv_bn(f"head.{lname}.conv2.weight", f"head.{lname}.bn2", f"{hdst}.c2")
        if f"head.{lname}.shortcut.0.weight" in sd:
            fold_conv_bn(f"head.{lname}.shortcut.0.weight", f"head.{lname}.shortcut.1", f"{hdst}.sc")
    fold_conv_bn("head.conv2.weight", "head.bn2", "h_c2")

    fold_conv_bn("xvector.tdnn.linear.weight", "xvector.tdnn.nonlinear.batchnorm", "tdnn")

    def add_bn(bn_prefix: str, dst_prefix: str):
        s, b = _bn_affine(
            sd[f"{bn_prefix}.weight"], sd[f"{bn_prefix}.bias"],
            sd[f"{bn_prefix}.running_mean"], sd[f"{bn_prefix}.running_var"], eps=1e-5,
        )
        add_p(f"{dst_prefix}.scale", s)
        add_p(f"{dst_prefix}.shift", b)

    for b_idx, n_layers in [(1, 12), (2, 24), (3, 16)]:
        for j in range(n_layers):
            src_l = f"xvector.block{b_idx}.tdnnd{j + 1}."
            dst_l = f"b{b_idx}.d.{j}."
            add_bn(f"{src_l}nonlinear1.batchnorm", f"{dst_l}bn1")
            add_p(f"{dst_l}l1.weight", sd[f"{src_l}linear1.weight"])
            add_bn(f"{src_l}nonlinear2.batchnorm", f"{dst_l}bn2")
            add_p(f"{dst_l}cam.loc.weight", sd[f"{src_l}cam_layer.linear_local.weight"])
            add_p(f"{dst_l}cam.l1.weight", sd[f"{src_l}cam_layer.linear1.weight"])
            add_p(f"{dst_l}cam.l1.bias", sd[f"{src_l}cam_layer.linear1.bias"])
            add_p(f"{dst_l}cam.l2.weight", sd[f"{src_l}cam_layer.linear2.weight"])
            add_p(f"{dst_l}cam.l2.bias", sd[f"{src_l}cam_layer.linear2.bias"])

        add_bn(f"xvector.transit{b_idx}.nonlinear.batchnorm", f"t{b_idx}.bn")
        add_p(f"t{b_idx}.conv.weight", sd[f"xvector.transit{b_idx}.linear.weight"])

    add_bn("xvector.out_nonlinear.batchnorm", "out_bn")

    # dense: Conv1d(1024->192, k=1, bias=False) + non-affine BatchNorm1d
    dw = sd["xvector.dense.linear.weight"].squeeze(-1) # (192, 1024)
    ones = torch.ones(dw.shape[0])
    zeros = torch.zeros(dw.shape[0])
    dw_fold, db_fold = _fold_bn(
        dw, ones, zeros,
        sd["xvector.dense.nonlinear.batchnorm.running_mean"],
        sd["xvector.dense.nonlinear.batchnorm.running_var"],
        eps=1e-5,
    )
    add_p("dense.weight", dw_fold)
    add_p("dense.bias", db_fold)

    _export_artifact("indextts_campplus", schema, params, out_path, quantize="F16")


def convert_gpt(src_dir: Path, out_path: Path, quantize: str, keep_f16: Path = None) -> None:
    print(f"\n=== Converting UnifiedVoice GPT ({quantize}) ===")
    schema = load_cpp_schema("indextts_gpt")
    params = []
    sd = torch.load(src_dir / "gpt.pth", map_location="cpu", weights_only=False)

    def add_p(name: str, t: torch.Tensor, force_f32: bool = False):
        params.append((name, _to_f32(t)))

    add_p("spk_proj.weight", sd["spk_emb_proj.weight"])
    add_p("spk_proj.bias", sd["spk_emb_proj.bias"])

    # Emo Conformer
    add_p("ec_conv.weight", sd["emo_conditioning_encoder.embed.conv.0.weight"])
    add_p("ec_conv.bias", sd["emo_conditioning_encoder.embed.conv.0.bias"])
    add_p("ec_out.weight", sd["emo_conditioning_encoder.embed.out.0.weight"])
    add_p("ec_out.bias", sd["emo_conditioning_encoder.embed.out.0.bias"])
    add_p("ec_pe", sd["emo_conditioning_encoder.embed.pos_enc.pe"].squeeze(0))
    add_p("ec_norm.weight", sd["emo_conditioning_encoder.after_norm.weight"])
    add_p("ec_norm.bias", sd["emo_conditioning_encoder.after_norm.bias"])

    for i in range(4):
        src_l = f"emo_conditioning_encoder.encoders.{i}."
        dst_l = f"ec.{i}."
        add_p(f"{dst_l}nm.weight", sd[f"{src_l}norm_mha.weight"])
        add_p(f"{dst_l}nm.bias", sd[f"{src_l}norm_mha.bias"])
        for k_src, k_dst in [("linear_q", "q"), ("linear_k", "k"), ("linear_v", "v"), ("linear_out", "out")]:
            add_p(f"{dst_l}sa.{k_dst}.weight", sd[f"{src_l}self_attn.{k_src}.weight"])
            add_p(f"{dst_l}sa.{k_dst}.bias", sd[f"{src_l}self_attn.{k_src}.bias"])
        add_p(f"{dst_l}sa.pos.weight", sd[f"{src_l}self_attn.linear_pos.weight"])
        add_p(f"{dst_l}sa.pbu", sd[f"{src_l}self_attn.pos_bias_u"])
        add_p(f"{dst_l}sa.pbv", sd[f"{src_l}self_attn.pos_bias_v"])

        add_p(f"{dst_l}nc.weight", sd[f"{src_l}norm_conv.weight"])
        add_p(f"{dst_l}nc.bias", sd[f"{src_l}norm_conv.bias"])
        add_p(f"{dst_l}cm.pw1.weight", sd[f"{src_l}conv_module.pointwise_conv1.weight"])
        add_p(f"{dst_l}cm.pw1.bias", sd[f"{src_l}conv_module.pointwise_conv1.bias"])
        add_p(f"{dst_l}cm.dw.weight", sd[f"{src_l}conv_module.depthwise_conv.weight"])
        add_p(f"{dst_l}cm.dw.bias", sd[f"{src_l}conv_module.depthwise_conv.bias"])
        add_p(f"{dst_l}cm.ln.weight", sd[f"{src_l}conv_module.norm.weight"])
        add_p(f"{dst_l}cm.ln.bias", sd[f"{src_l}conv_module.norm.bias"])
        add_p(f"{dst_l}cm.pw2.weight", sd[f"{src_l}conv_module.pointwise_conv2.weight"])
        add_p(f"{dst_l}cm.pw2.bias", sd[f"{src_l}conv_module.pointwise_conv2.bias"])

        add_p(f"{dst_l}nf.weight", sd[f"{src_l}norm_ff.weight"])
        add_p(f"{dst_l}nf.bias", sd[f"{src_l}norm_ff.bias"])
        add_p(f"{dst_l}ff.w1.weight", sd[f"{src_l}feed_forward.w_1.weight"])
        add_p(f"{dst_l}ff.w1.bias", sd[f"{src_l}feed_forward.w_1.bias"])
        add_p(f"{dst_l}ff.w2.weight", sd[f"{src_l}feed_forward.w_2.weight"])
        add_p(f"{dst_l}ff.w2.bias", sd[f"{src_l}feed_forward.w_2.bias"])

        add_p(f"{dst_l}no.weight", sd[f"{src_l}norm_final.weight"])
        add_p(f"{dst_l}no.bias", sd[f"{src_l}norm_final.bias"])

    # Emo Perceiver
    add_p("ep_pc.weight", sd["emo_perceiver_encoder.proj_context.weight"])
    add_p("ep_pc.bias", sd["emo_perceiver_encoder.proj_context.bias"])
    add_p("ep_lat", sd["emo_perceiver_encoder.latents"])
    for i in range(2):
        src_l = f"emo_perceiver_encoder.layers.{i}."
        dst_l = f"ep.{i}."
        add_p(f"{dst_l}q.weight", sd[f"{src_l}0.to_q.weight"])
        add_p(f"{dst_l}kv.weight", sd[f"{src_l}0.to_kv.weight"])
        add_p(f"{dst_l}out.weight", sd[f"{src_l}0.to_out.weight"])
        add_p(f"{dst_l}ff1.weight", sd[f"{src_l}1.0.weight"])
        add_p(f"{dst_l}ff1.bias", sd[f"{src_l}1.0.bias"])
        add_p(f"{dst_l}ff2.weight", sd[f"{src_l}1.2.weight"])
        add_p(f"{dst_l}ff2.bias", sd[f"{src_l}1.2.bias"])
    add_p("ep_gamma", sd["emo_perceiver_encoder.norm.gamma"])

    add_p("ev_l1.weight", sd["emovec_layer.weight"])
    add_p("ev_l1.bias", sd["emovec_layer.bias"])
    add_p("ev_l2.weight", sd["emo_layer.weight"])
    add_p("ev_l2.bias", sd["emo_layer.bias"])

    # Embeddings & Emotion Matrices
    add_p("txt_emb.weight", sd["text_embedding.weight"])
    add_p("lang_emb.weight", sd["lang_embedding.weight"])
    add_p("mel_emb.weight", sd["mel_embedding.weight"])
    add_p("txt_pe.weight", sd["text_pos_embedding.emb.weight"])
    add_p("mel_pe.weight", sd["mel_pos_embedding.emb.weight"])
    add_p("emo_spk_mat", torch.load(src_dir / "feat1.pt", map_location="cpu", weights_only=False), force_f32=True)
    add_p("emo_vec_mat", torch.load(src_dir / "feat2.pt", map_location="cpu", weights_only=False), force_f32=True)

    # 24 GPT-2 layers (Conv1D weights stored (in, out) -> transpose to (out, in)!)
    for i in range(24):
        src_l = f"gpt.h.{i}."
        dst_l = f"h.{i}."
        add_p(f"{dst_l}ln1.weight", sd[f"{src_l}ln_1.weight"])
        add_p(f"{dst_l}ln1.bias", sd[f"{src_l}ln_1.bias"])
        add_p(f"{dst_l}c_attn.weight", sd[f"{src_l}attn.c_attn.weight"].t())
        add_p(f"{dst_l}c_attn.bias", sd[f"{src_l}attn.c_attn.bias"])
        add_p(f"{dst_l}c_proj.weight", sd[f"{src_l}attn.c_proj.weight"].t())
        add_p(f"{dst_l}c_proj.bias", sd[f"{src_l}attn.c_proj.bias"])
        add_p(f"{dst_l}ln2.weight", sd[f"{src_l}ln_2.weight"])
        add_p(f"{dst_l}ln2.bias", sd[f"{src_l}ln_2.bias"])
        add_p(f"{dst_l}fc.weight", sd[f"{src_l}mlp.c_fc.weight"].t())
        add_p(f"{dst_l}fc.bias", sd[f"{src_l}mlp.c_fc.bias"])
        add_p(f"{dst_l}fcp.weight", sd[f"{src_l}mlp.c_proj.weight"].t())
        add_p(f"{dst_l}fcp.bias", sd[f"{src_l}mlp.c_proj.bias"])

    add_p("ln_f.weight", sd["gpt.ln_f.weight"])
    add_p("ln_f.bias", sd["gpt.ln_f.bias"])
    add_p("fn.weight", sd["final_norm.weight"])
    add_p("fn.bias", sd["final_norm.bias"])
    add_p("mel_head.weight", sd["mel_head.weight"])
    add_p("mel_head.bias", sd["mel_head.bias"])

    del sd
    gc.collect()

    _export_artifact(
        "indextts_gpt", schema, params, out_path, quantize=quantize,
        policy_path=_SCRIPT_DIR / "gpt_q4.json", keep_f16_path=keep_f16,
    )


def convert_codec(src_dir: Path, out_path: Path) -> None:
    print("\n=== Converting EnhancedCodec Decoder (F16) ===")
    schema = load_cpp_schema("indextts_codec")
    params = []
    sd = torch.load(src_dir / "codec.pth", map_location="cpu", weights_only=False)["model"]

    def add_p(name: str, t: torch.Tensor):
        params.append((name, _to_f32(t)))

    add_p("vq_cb", sd["quantizer.quantizers.0.codebook.weight"])
    op_w = _fold_weight_norm(sd["quantizer.quantizers.0.out_project.weight_g"], sd["quantizer.quantizers.0.out_project.weight_v"])
    add_p("vq_op.weight", op_w)
    add_p("vq_op.bias", sd["quantizer.quantizers.0.out_project.bias"])

    add_p("dec_emb.weight", sd["decoder.0.embed.weight"])
    add_p("dec_emb.bias", sd["decoder.0.embed.bias"])
    add_p("dec_n.weight", sd["decoder.0.norm.weight"])
    add_p("dec_n.bias", sd["decoder.0.norm.bias"])
    for i in range(12):
        src_l = f"decoder.0.convnext.{i}."
        dst_l = f"dec_b.{i}."
        add_p(f"{dst_l}dwconv.weight", sd[f"{src_l}dwconv.weight"])
        add_p(f"{dst_l}dwconv.bias", sd[f"{src_l}dwconv.bias"])
        add_p(f"{dst_l}norm.weight", sd[f"{src_l}norm.weight"])
        add_p(f"{dst_l}norm.bias", sd[f"{src_l}norm.bias"])
        add_p(f"{dst_l}pwconv1.weight", sd[f"{src_l}pwconv1.weight"])
        add_p(f"{dst_l}pwconv1.bias", sd[f"{src_l}pwconv1.bias"])
        add_p(f"{dst_l}pwconv2.weight", sd[f"{src_l}pwconv2.weight"])
        add_p(f"{dst_l}pwconv2.bias", sd[f"{src_l}pwconv2.bias"])
        add_p(f"{dst_l}gamma", sd[f"{src_l}gamma"])

    add_p("dec_fn.weight", sd["decoder.0.final_layer_norm.weight"])
    add_p("dec_fn.bias", sd["decoder.0.final_layer_norm.bias"])
    add_p("dec_proj.weight", sd["decoder.1.weight"])
    add_p("dec_proj.bias", sd["decoder.1.bias"])
    add_p("up.weight", sd["up.weight"])
    add_p("up.bias", sd["up.bias"])

    _export_artifact("indextts_codec", schema, params, out_path, quantize="F16")


def convert_s2mel(src_dir: Path, out_path: Path) -> None:
    print("\n=== Converting S2Mel LengthRegulator + DiT + WaveNet (F16) ===")
    schema = load_cpp_schema("indextts_s2mel")
    params = []
    net = torch.load(src_dir / "s2mel.pth", map_location="cpu", weights_only=False)["net"]
    lr_sd = net["length_regulator"]
    cfm_sd = net["cfm"]

    def add_p(name: str, t: torch.Tensor):
        params.append((name, _to_f32(t)))

    # LengthRegulator
    add_p("lr.in_proj.weight", lr_sd["content_in_proj.weight"])
    add_p("lr.in_proj.bias", lr_sd["content_in_proj.bias"])
    for b_idx in range(4):
        c_idx = b_idx * 3
        n_idx = b_idx * 3 + 1
        add_p(f"lr.b.{b_idx}.c.weight", lr_sd[f"model.{c_idx}.weight"])
        add_p(f"lr.b.{b_idx}.c.bias", lr_sd[f"model.{c_idx}.bias"])
        add_p(f"lr.b.{b_idx}.nw", lr_sd[f"model.{n_idx}.weight"])
        add_p(f"lr.b.{b_idx}.nb", lr_sd[f"model.{n_idx}.bias"])
    add_p("lr.out.weight", lr_sd["model.12.weight"])
    add_p("lr.out.bias", lr_sd["model.12.bias"])

    # DiT Estimator
    for t_src, t_dst in [("estimator.t_embedder", "t1"), ("estimator.t_embedder2", "t2")]:
        add_p(f"{t_dst}.l0.weight", cfm_sd[f"{t_src}.mlp.0.weight"])
        add_p(f"{t_dst}.l0.bias", cfm_sd[f"{t_src}.mlp.0.bias"])
        add_p(f"{t_dst}.l2.weight", cfm_sd[f"{t_src}.mlp.2.weight"])
        add_p(f"{t_dst}.l2.bias", cfm_sd[f"{t_src}.mlp.2.bias"])

    add_p("cp.weight", cfm_sd["estimator.cond_projection.weight"])
    add_p("cp.bias", cfm_sd["estimator.cond_projection.bias"])
    add_p("merge.weight", cfm_sd["estimator.cond_x_merge_linear.weight"])
    add_p("merge.bias", cfm_sd["estimator.cond_x_merge_linear.bias"])

    for i in range(13):
        src_l = f"estimator.transformer.layers.{i}."
        dst_l = f"tr.{i}."
        add_p(f"{dst_l}an.proj.weight", cfm_sd[f"{src_l}attention_norm.project_layer.weight"])
        add_p(f"{dst_l}an.proj.bias", cfm_sd[f"{src_l}attention_norm.project_layer.bias"])
        add_p(f"{dst_l}an.nw", cfm_sd[f"{src_l}attention_norm.norm.weight"])
        add_p(f"{dst_l}wqkv.weight", cfm_sd[f"{src_l}attention.wqkv.weight"])
        add_p(f"{dst_l}wo.weight", cfm_sd[f"{src_l}attention.wo.weight"])
        add_p(f"{dst_l}fn.proj.weight", cfm_sd[f"{src_l}ffn_norm.project_layer.weight"])
        add_p(f"{dst_l}fn.proj.bias", cfm_sd[f"{src_l}ffn_norm.project_layer.bias"])
        add_p(f"{dst_l}fn.nw", cfm_sd[f"{src_l}ffn_norm.norm.weight"])
        add_p(f"{dst_l}w1.weight", cfm_sd[f"{src_l}feed_forward.w1.weight"])
        add_p(f"{dst_l}w3.weight", cfm_sd[f"{src_l}feed_forward.w3.weight"])
        add_p(f"{dst_l}w2.weight", cfm_sd[f"{src_l}feed_forward.w2.weight"])
        if i > 6 and f"{src_l}skip_in_linear.weight" in cfm_sd:
            add_p(f"{dst_l}si.weight", cfm_sd[f"{src_l}skip_in_linear.weight"])
            add_p(f"{dst_l}si.bias", cfm_sd[f"{src_l}skip_in_linear.bias"])

    add_p("tr_n.proj.weight", cfm_sd["estimator.transformer.norm.project_layer.weight"])
    add_p("tr_n.proj.bias", cfm_sd["estimator.transformer.norm.project_layer.bias"])
    add_p("tr_n.nw", cfm_sd["estimator.transformer.norm.norm.weight"])
    add_p("sl.weight", cfm_sd["estimator.skip_linear.weight"])
    add_p("sl.bias", cfm_sd["estimator.skip_linear.bias"])
    add_p("c1.weight", cfm_sd["estimator.conv1.weight"])
    add_p("c1.bias", cfm_sd["estimator.conv1.bias"])

    # WaveNet (fold weight_norm!)
    wc_w = _fold_weight_norm(cfm_sd["estimator.wavenet.cond_layer.conv.conv.weight_g"],
                             cfm_sd["estimator.wavenet.cond_layer.conv.conv.weight_v"])
    add_p("wn.cond.weight", wc_w)
    add_p("wn.cond.bias", cfm_sd["estimator.wavenet.cond_layer.conv.conv.bias"])
    for i in range(8):
        in_w = _fold_weight_norm(cfm_sd[f"estimator.wavenet.in_layers.{i}.conv.conv.weight_g"],
                                 cfm_sd[f"estimator.wavenet.in_layers.{i}.conv.conv.weight_v"])
        add_p(f"wn.L.{i}.in.weight", in_w)
        add_p(f"wn.L.{i}.in.bias", cfm_sd[f"estimator.wavenet.in_layers.{i}.conv.conv.bias"])
        rs_w = _fold_weight_norm(cfm_sd[f"estimator.wavenet.res_skip_layers.{i}.conv.conv.weight_g"],
                                 cfm_sd[f"estimator.wavenet.res_skip_layers.{i}.conv.conv.weight_v"])
        add_p(f"wn.L.{i}.rs.weight", rs_w)
        add_p(f"wn.L.{i}.rs.bias", cfm_sd[f"estimator.wavenet.res_skip_layers.{i}.conv.conv.bias"])

    add_p("rp.weight", cfm_sd["estimator.res_projection.weight"])
    add_p("rp.bias", cfm_sd["estimator.res_projection.bias"])
    add_p("fl_m.weight", cfm_sd["estimator.final_layer.adaLN_modulation.1.weight"])
    add_p("fl_m.bias", cfm_sd["estimator.final_layer.adaLN_modulation.1.bias"])
    fl_w = _fold_weight_norm(cfm_sd["estimator.final_layer.linear.weight_g"],
                             cfm_sd["estimator.final_layer.linear.weight_v"])
    add_p("fl_l.weight", fl_w)
    add_p("fl_l.bias", cfm_sd["estimator.final_layer.linear.bias"])
    add_p("c2.weight", cfm_sd["estimator.conv2.weight"])
    add_p("c2.bias", cfm_sd["estimator.conv2.bias"])

    _export_artifact("indextts_s2mel", schema, params, out_path, quantize="F16")


def convert_bigvgan(src_dir: Path, out_path: Path) -> None:
    print("\n=== Converting BigVGAN v2 (F16) ===")
    schema = load_cpp_schema("indextts_bigvgan")
    params = []
    sd = torch.load(src_dir / "hf_cache" / "bigvgan" / "bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]

    def add_p(name: str, t: torch.Tensor, force_f32: bool = False):
        params.append((name, _to_f32(t)))

    def add_act(src_prefix: str, dst_prefix: str):
        # SnakeBeta with alpha_logscale=True -> alpha = exp(raw), beta = exp(raw) in F32
        alpha = torch.exp(sd[f"{src_prefix}.act.alpha"].float()).reshape(-1)
        beta = torch.exp(sd[f"{src_prefix}.act.beta"].float()).reshape(-1)
        C = int(alpha.shape[0])
        # ggml_ops_alias_free_activation expects [k=12, 1, C] -> (C, 1, 12) in numpy
        up_f = sd[f"{src_prefix}.upsample.filter"].float().reshape(1, 1, 12).expand(C, 1, 12).contiguous()
        dn_f = sd[f"{src_prefix}.downsample.lowpass.filter"].float().reshape(1, 1, 12).expand(C, 1, 12).contiguous()
        add_p(f"{dst_prefix}.alpha", alpha, force_f32=True)
        add_p(f"{dst_prefix}.beta", beta, force_f32=True)
        add_p(f"{dst_prefix}.up_filter", up_f, force_f32=True)
        add_p(f"{dst_prefix}.down_filter", dn_f, force_f32=True)

    add_p("pre.weight", _fold_weight_norm(sd["conv_pre.weight_g"], sd["conv_pre.weight_v"]))
    add_p("pre.bias", sd["conv_pre.bias"])

    for s in range(6):
        add_p(f"ups.{s}.weight", _fold_weight_norm(sd[f"ups.{s}.0.weight_g"], sd[f"ups.{s}.0.weight_v"]))
        add_p(f"ups.{s}.bias", sd[f"ups.{s}.0.bias"])
        for b in range(3):
            rb_idx = s * 3 + b
            src_rb = f"resblocks.{rb_idx}."
            dst_rb = f"rb.{rb_idx}."
            for j in range(3):
                add_p(f"{dst_rb}c1.{j}.weight", _fold_weight_norm(sd[f"{src_rb}convs1.{j}.weight_g"], sd[f"{src_rb}convs1.{j}.weight_v"]))
                add_p(f"{dst_rb}c1.{j}.bias", sd[f"{src_rb}convs1.{j}.bias"])
                add_p(f"{dst_rb}c2.{j}.weight", _fold_weight_norm(sd[f"{src_rb}convs2.{j}.weight_g"], sd[f"{src_rb}convs2.{j}.weight_v"]))
                add_p(f"{dst_rb}c2.{j}.bias", sd[f"{src_rb}convs2.{j}.bias"])
            for j in range(6):
                add_act(f"{src_rb}activations.{j}", f"{dst_rb}act.{j}")

    add_act("activation_post", "pa")
    add_p("post.weight", _fold_weight_norm(sd["conv_post.weight_g"], sd["conv_post.weight_v"]))

    _export_artifact("indextts_bigvgan", schema, params, out_path, quantize="F16")


def main():
    parser = argparse.ArgumentParser(description="Convert IndexTTS-2.5 checkpoints to GGML-Forge GGUFs")
    parser.add_argument("--src", type=Path, default=Path(r"D:\Projects\Research\Speech\index-tts\checkpoints"))
    parser.add_argument("--dst", type=Path, default=_REPOSITORY_ROOT / "models" / "tts" / "indextts" / "weights")
    parser.add_argument("--quantize", type=str, default="Q4_K_M", choices=["Q4_K_M", "F16"])
    parser.add_argument("--parity-dir", type=Path, default=None, help="Optional dir to keep temp F16 gpt & w2v_bert GGUFs")
    parser.add_argument("--only", type=str, default="all")
    args = parser.parse_args()

    q = args.quantize
    suffix = "q4_k_m" if q == "Q4_K_M" else "f16"
    targets = set(args.only.split(",")) if args.only != "all" else {"w2v_bert", "campplus", "gpt", "codec", "s2mel", "bigvgan"}

    if "w2v_bert" in targets:
        keep_f16 = (args.parity_dir / "indextts_w2v_bert_f16.gguf") if (args.parity_dir and q != "F16") else None
        convert_w2v_bert(args.src, args.dst / f"indextts_w2v_bert_{suffix}.gguf", q, keep_f16)
    if "campplus" in targets:
        convert_campplus(args.src, args.dst / "indextts_campplus_f16.gguf")
    if "gpt" in targets:
        keep_f16 = (args.parity_dir / "indextts_gpt_f16.gguf") if (args.parity_dir and q != "F16") else None
        convert_gpt(args.src, args.dst / f"indextts_gpt_{suffix}.gguf", q, keep_f16)
    if "codec" in targets:
        convert_codec(args.src, args.dst / "indextts_codec_f16.gguf")
    if "s2mel" in targets:
        convert_s2mel(args.src, args.dst / "indextts_s2mel_f16.gguf")
    if "bigvgan" in targets:
        convert_bigvgan(args.src, args.dst / "indextts_bigvgan_f16.gguf")


if __name__ == "__main__":
    main()
