#!/usr/bin/env python3
"""GGUF exporter for Kokoro-82M (v1.0 & v1.1-zh), voice packs, and lexicons."""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

_SCRIPT_DIR = Path(__file__).resolve().parent
for candidate in (_SCRIPT_DIR, *_SCRIPT_DIR.parents):
    if (candidate / "CMakeLists.txt").is_file() and (candidate / "scripts" / "conversion" / "common").is_dir():
        _ROOT_DIR = candidate
        break
else:
    raise RuntimeError("Cannot locate repository root")

sys.path.insert(1, str(_ROOT_DIR / "gguf-py"))
sys.path.insert(1, str(_ROOT_DIR / "scripts"))

from gguf import GGUFWriter, GGMLQuantizationType
from conversion.common.model import ModelArtifact
from conversion.common.quantization import QuantizationPolicy, SUPPORTED_TARGETS
from conversion.common.schema_tool import load_cpp_schema


def _fold_weight_norm_legacy(sub: Dict[str, torch.Tensor]) -> Dict[str, np.ndarray]:
    """Fold PyTorch weight_g + weight_v (legacy weight_norm along dim 0) into plain .weight."""
    out: Dict[str, np.ndarray] = {}
    handled = set()
    for k in sorted(sub.keys()):
        if not k.endswith(".weight_g"):
            continue
        base = k[: -len(".weight_g")]
        kv = base + ".weight_v"
        if kv not in sub:
            raise KeyError(f"Missing paired weight_v for {k}")
        g = sub[k].detach().float().numpy()
        v = sub[kv].detach().float().numpy()
        norm = np.sqrt(np.maximum(1e-12, np.sum(v * v, axis=tuple(range(1, v.ndim)), keepdims=True)))
        out[base + ".weight"] = g * (v / norm)
        handled.add(k)
        handled.add(kv)
    for k, v in sub.items():
        if k in handled:
            continue
        out[k] = v.detach().float().numpy()
    return out


_ADAIN_RESBLK_RE = re.compile(r"^(conv1|conv2|conv1x1|pool|norm1\.fc|norm2\.fc)\.(weight|bias)$")
_GEN_RB_RE = re.compile(r"^generator\.(resblocks|noise_res)\.(\d+)\.(.+)$")
_GEN_RB_TAIL_RE = re.compile(r"^(convs1|convs2|adain1|adain2|alpha1|alpha2)\.(\d+)(?:\.(.+))?$")


def _map_adain_resblk(tail: str) -> str:
    m = _ADAIN_RESBLK_RE.match(tail)
    if not m:
        raise KeyError(f"Unmapped AdainResBlk1d suffix: {tail}")
    sub, wb = m.group(1), m.group(2)
    if sub == "conv1x1":
        sub = "c1x1"
    return f"{sub}.{wb}"


def _map_bilstm(tail: str) -> str:
    mapping = {
        "weight_ih_l0": "w_ih_f",
        "weight_hh_l0": "w_hh_f",
        "bias_ih_l0": "b_ih_f",
        "bias_hh_l0": "b_hh_f",
        "weight_ih_l0_reverse": "w_ih_r",
        "weight_hh_l0_reverse": "w_hh_r",
        "bias_ih_l0_reverse": "b_ih_r",
        "bias_hh_l0_reverse": "b_hh_r",
    }
    if tail not in mapping:
        raise KeyError(f"Unmapped LSTM suffix: {tail}")
    return mapping[tail]


def _collect_parameters(ckpt_path: Path) -> Dict[str, np.ndarray]:
    sd = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    params: Dict[str, np.ndarray] = {}

    # 1. bert
    bert = _fold_weight_norm_legacy(sd["bert"])
    bert_map = {
        "embeddings.word_embeddings.weight": "bert.we.weight",
        "embeddings.position_embeddings.weight": "bert.pe.weight",
        "embeddings.token_type_embeddings.weight": "bert.te.weight",
        "embeddings.LayerNorm.weight": "bert.eln.weight",
        "embeddings.LayerNorm.bias": "bert.eln.bias",
        "encoder.embedding_hidden_mapping_in.weight": "bert.eproj.weight",
        "encoder.embedding_hidden_mapping_in.bias": "bert.eproj.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.query.weight": "bert.q.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.query.bias": "bert.q.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.key.weight": "bert.k.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.key.bias": "bert.k.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.value.weight": "bert.v.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.value.bias": "bert.v.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.dense.weight": "bert.dense.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.dense.bias": "bert.dense.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.weight": "bert.att_ln.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.attention.LayerNorm.bias": "bert.att_ln.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.ffn.weight": "bert.ffn.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.ffn.bias": "bert.ffn.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.ffn_output.weight": "bert.ffn_out.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.ffn_output.bias": "bert.ffn_out.bias",
        "encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.weight": "bert.full_ln.weight",
        "encoder.albert_layer_groups.0.albert_layers.0.full_layer_layer_norm.bias": "bert.full_ln.bias",
    }
    for k, arr in bert.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean.startswith("pooler."):
            continue
        if clean not in bert_map:
            raise KeyError(f"Unmapped bert key: {clean}")
        params[bert_map[clean]] = arr

    # 2. bert_encoder
    benc = sd["bert_encoder"]
    for k, v in benc.items():
        clean = k[7:] if k.startswith("module.") else k
        params[f"bert_enc.{clean}"] = v.detach().float().numpy()

    # 3. text_encoder
    te = _fold_weight_norm_legacy(sd["text_encoder"])
    for k, arr in te.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean == "embedding.weight":
            params["te.emb.weight"] = arr
        elif clean.startswith("cnn."):
            parts = clean.split(".")
            idx = parts[1]
            stage = parts[2]
            wb = parts[3]
            if stage == "0":
                params[f"te.c{idx}.{wb}"] = arr
            elif stage == "1":
                params[f"te.n{idx}.{'weight' if wb == 'gamma' else 'bias'}"] = arr
            else:
                raise KeyError(f"Unexpected te.cnn key: {clean}")
        elif clean.startswith("lstm."):
            params[f"te.lstm.{_map_bilstm(clean[len('lstm.'):])}"] = arr
        else:
            raise KeyError(f"Unmapped text_encoder key: {clean}")

    # 4. predictor
    pred = _fold_weight_norm_legacy(sd["predictor"])
    for k, arr in pred.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean.startswith("text_encoder.lstms."):
            rest = clean[len("text_encoder.lstms."):]
            idx_str, tail = rest.split(".", 1)
            raw_idx = int(idx_str)
            pair_idx = raw_idx // 2
            if raw_idx % 2 == 0:
                params[f"pred.de.l{pair_idx}.{_map_bilstm(tail)}"] = arr
            else:
                params[f"pred.de.n{pair_idx}.{tail}"] = arr
        elif clean.startswith("lstm."):
            params[f"pred.lstm.{_map_bilstm(clean[len('lstm.'):])}"] = arr
        elif clean.startswith("duration_proj.linear_layer."):
            params[f"pred.dproj.{clean[len('duration_proj.linear_layer.'):]}"] = arr
        elif clean.startswith("shared."):
            params[f"pred.shared.{_map_bilstm(clean[len('shared.'):])}"] = arr
        elif clean.startswith("F0.") or clean.startswith("N."):
            branch = "f0" if clean.startswith("F0.") else "n"
            idx_str, tail = clean[clean.find(".") + 1:].split(".", 1)
            params[f"pred.{branch}_{idx_str}.{_map_adain_resblk(tail)}"] = arr
        elif clean.startswith("F0_proj."):
            params[f"pred.f0_proj.{clean[len('F0_proj.'):]}"] = arr
        elif clean.startswith("N_proj."):
            params[f"pred.n_proj.{clean[len('N_proj.'):]}"] = arr
        else:
            raise KeyError(f"Unmapped predictor key: {clean}")

    # 5. decoder
    dec = _fold_weight_norm_legacy(sd["decoder"])
    for k, arr in dec.items():
        clean = k[7:] if k.startswith("module.") else k
        if clean.startswith("F0_conv."):
            params[f"dec.f0c.{clean[len('F0_conv.'):]}"] = arr
        elif clean.startswith("N_conv."):
            params[f"dec.nc.{clean[len('N_conv.'):]}"] = arr
        elif clean.startswith("asr_res.0."):
            params[f"dec.asr.{clean[len('asr_res.0.'):]}"] = arr
        elif clean.startswith("encode."):
            params[f"dec.enc.{_map_adain_resblk(clean[len('encode.'):])}"] = arr
        elif clean.startswith("decode."):
            idx_str, tail = clean[len("decode."):].split(".", 1)
            params[f"dec.d{idx_str}.{_map_adain_resblk(tail)}"] = arr
        elif clean.startswith("generator.m_source.l_linear."):
            params[f"dec.gen.src_lin.{clean[len('generator.m_source.l_linear.'):]}"] = arr
        elif clean.startswith("generator.ups."):
            params[f"dec.gen.ups.{clean[len('generator.ups.'):]}"] = arr
        elif clean.startswith("generator.noise_convs."):
            params[f"dec.gen.nc.{clean[len('generator.noise_convs.'):]}"] = arr
        elif clean.startswith("generator.conv_post."):
            params[f"dec.gen.cpost.{clean[len('generator.conv_post.'):]}"] = arr
        else:
            m = _GEN_RB_RE.match(clean)
            if not m:
                raise KeyError(f"Unmapped decoder key: {clean}")
            block_kind = "rb" if m.group(1) == "resblocks" else "nr"
            idx_str, tail = m.group(2), m.group(3)
            tm = _GEN_RB_TAIL_RE.match(tail)
            if not tm:
                raise KeyError(f"Unmapped generator resblock suffix: {clean}")
            sub_kind, sub_idx, wb = tm.group(1), tm.group(2), tm.group(3)
            if sub_kind in ("alpha1", "alpha2"):
                mapped_sub = "a1" if sub_kind == "alpha1" else "a2"
                params[f"dec.gen.{block_kind}.{idx_str}.{mapped_sub}.{sub_idx}"] = arr.reshape(-1)
            elif sub_kind in ("convs1", "convs2"):
                mapped_sub = "c1" if sub_kind == "convs1" else "c2"
                params[f"dec.gen.{block_kind}.{idx_str}.{mapped_sub}.{sub_idx}.{wb}"] = arr
            elif sub_kind in ("adain1", "adain2"):
                mapped_sub = "n1" if sub_kind == "adain1" else "n2"
                params[f"dec.gen.{block_kind}.{idx_str}.{mapped_sub}.{sub_idx}.{wb}"] = arr
            else:
                raise KeyError(f"Unexpected generator resblock sub: {clean}")

    return params


def convert_model(
    src_dir: Path,
    ckpt_name: str,
    default_speaker: str,
    dst_path: str,
    target_type: str,
    policy: Optional[QuantizationPolicy],
) -> None:
    with open(src_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    params = _collect_parameters(src_dir / ckpt_name)
    schema = load_cpp_schema("kokoro_82m")
    artifact = ModelArtifact(
        dst_path,
        "kokoro_82m",
        schema=schema,
        target_type=target_type,
        policy=policy,
    )

    artifact.add_string("general.name", f"Kokoro-82M ({src_dir.name})")
    artifact.add_uint32("kokoro.sample_rate", 24000)
    artifact.add_uint32("kokoro.hidden_dim", int(cfg["hidden_dim"]))
    artifact.add_uint32("kokoro.style_dim", int(cfg["style_dim"]))
    artifact.add_uint32("kokoro.n_layer", int(cfg["n_layer"]))
    artifact.add_uint32("kokoro.n_token", int(cfg["n_token"]))
    artifact.add_uint32("kokoro.max_dur", int(cfg["max_dur"]))
    artifact.add_uint32("kokoro.text_encoder_kernel_size", int(cfg["text_encoder_kernel_size"]))
    artifact.add_uint32("kokoro.albert_hidden", int(cfg["plbert"]["hidden_size"]))
    artifact.add_uint32("kokoro.albert_heads", int(cfg["plbert"]["num_attention_heads"]))
    artifact.add_uint32("kokoro.albert_num_layers", int(cfg["plbert"]["num_hidden_layers"]))
    artifact.add_string("kokoro.default_speaker", default_speaker)

    vocab_tokens = []
    vocab_ids = []
    for k, v in cfg["vocab"].items():
        vocab_tokens.append(str(k))
        vocab_ids.append(int(v))
    artifact.add_array("kokoro.vocab_tokens", vocab_tokens)
    artifact.add_array("kokoro.vocab_ids", vocab_ids)

    for k in sorted(params.keys()):
        artifact.parameter(k, params[k].astype(np.float32, copy=False))

    print(f"Converting {src_dir.name} ({len(params)} tensors, target={target_type}) -> {dst_path}")
    artifact.write()


def pack_voices(src_voices_dir: Path, dst_path: Path, default_voice: str) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pt_files = sorted(src_voices_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(f"No .pt voice files in {src_voices_dir}")
    writer = GGUFWriter(str(dst_path), "kokoro_voices")
    writer.add_string("kokoro.default_voice", default_voice)
    for pf in pt_files:
        arr = torch.load(str(pf), map_location="cpu", weights_only=True).detach().float().numpy()
        arr = arr.reshape(-1, 256).astype(np.float32) # [510, 256] -> GGML [256, 510]
        writer.add_tensor(pf.stem, arr, raw_dtype=GGMLQuantizationType.F32)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    size_mb = dst_path.stat().st_size / (1024 ** 2)
    print(f"Packed {len(pt_files)} voices -> {dst_path} ({size_mb:.1f} MB)")


def export_lexicons(dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    misaki_data = _ROOT_DIR / ".references" / "misaki" / "misaki" / "data"

    def write_en(gold_name: str, silver_name: str, out_name: str) -> None:
        merged: Dict[str, str] = {}
        # Load silver first, then gold so gold overrides silver
        for fname in (silver_name, gold_name):
            p = misaki_data / fname
            if not p.is_file():
                continue
            with open(p, "r", encoding="utf-8") as f:
                doc = json.load(f)
            for k, v in doc.items():
                if isinstance(v, dict):
                    val = v.get("DEFAULT")
                    if not val:
                        for sub_v in v.values():
                            if isinstance(sub_v, str) and sub_v:
                                val = sub_v
                                break
                elif isinstance(v, str):
                    val = v
                else:
                    val = None
                if val and "\t" not in k and "\n" not in val:
                    merged[k] = val
        out_p = dst_dir / out_name
        with open(out_p, "w", encoding="utf-8") as f:
            for k in sorted(merged.keys()):
                f.write(f"{k}\t{merged[k]}\n")
        print(f"Exported {len(merged)} entries -> {out_p}")

    write_en("us_gold.json", "us_silver.json", "en_us_lexicon.tsv")
    write_en("gb_gold.json", "gb_silver.json", "en_gb_lexicon.tsv")

    # Chinese pinyin single + phrase TSVs from repo GPT-SoVITS resources + ZHFrontend overrides
    dict_dir = _ROOT_DIR / "models" / "tts" / "gpt_sovits" / "resources" / "dictionaries"
    single_src = dict_dir / "pinyin_single.txt"
    phrase_src = dict_dir / "pinyin_phrase.txt"

    singles: Dict[str, str] = {}
    if single_src.is_file():
        with open(single_src, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2 and parts[0] and parts[1]:
                    first_py = parts[1].split(",")[0].strip()
                    if first_py:
                        singles[parts[0]] = first_py
    # ZHFrontend single overrides
    singles.update({
        "嗯": "en2", "嗲": "dia3", "呗": "bei5", "不": "bu4",
        "咗": "zuo5", "嘞": "lei5", "的": "de5", "了": "le5", "着": "zhe5", "地": "de5",
    })
    with open(dst_dir / "zh_pinyin_single.tsv", "w", encoding="utf-8") as f:
        for k in sorted(singles.keys()):
            f.write(f"{k}\t{singles[k]}\n")
    print(f"Exported {len(singles)} entries -> {dst_dir / 'zh_pinyin_single.tsv'}")

    phrases: Dict[str, str] = {}
    if phrase_src.is_file():
        with open(phrase_src, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) >= 2 and parts[0] and parts[1]:
                    phrases[parts[0]] = " ".join(parts[1].split())
    phrases.update({
        "开户行": "kai1 hu4 hang2", "发卡行": "fa4 ka3 hang2",
        "放款行": "fang4 kuan3 hang2", "茧行": "jian3 hang2",
        "行号": "hang2 hao4", "各地": "ge4 di4",
        "借还款": "jie4 huan2 kuan3", "时间为": "shi2 jian1 wei2",
        "为准": "wei2 zhun3", "色差": "se4 cha1",
        "掺和": "chan1 huo5",
    })
    with open(dst_dir / "zh_pinyin_phrase.tsv", "w", encoding="utf-8") as f:
        for k in sorted(phrases.keys()):
            f.write(f"{k}\t{phrases[k]}\n")
    print(f"Exported {len(phrases)} entries -> {dst_dir / 'zh_pinyin_phrase.tsv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Kokoro-82M GGUF Conversion, Voices & Lexicons")
    parser.add_argument("--action", choices=["all", "v1.1-zh", "v1.0", "lexicons", "voices"], default="all")
    parser.add_argument("--v11-src", default=r"D:\Weights\TTS\Kokoro-82M-v1.1-zh")
    parser.add_argument("--v10-src", default=r"D:\Weights\TTS\Kokoro-82M")
    parser.add_argument("--out-dir", default=str(_ROOT_DIR / "models" / "tts" / "kokoro"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    q8_policy = QuantizationPolicy.from_file(str(_SCRIPT_DIR / "kokoro_q8.json"), "Q8_0")

    if args.action in ("all", "lexicons"):
        export_lexicons(out_dir / "resources")

    if args.action in ("all", "voices"):
        pack_voices(Path(args.v11_src) / "voices", out_dir / "voices" / "voices_v1_1_zh.gguf", "zf_001")
        pack_voices(Path(args.v10_src) / "voices", out_dir / "voices" / "voices_v1_0.gguf", "af_heart")

    if args.action in ("all", "v1.1-zh"):
        convert_model(Path(args.v11_src), "kokoro-v1_1-zh.pth", "zf_001",
                      str(out_dir / "weights" / "kokoro_v1_1_zh_f16.gguf"), "F16", None)
        convert_model(Path(args.v11_src), "kokoro-v1_1-zh.pth", "zf_001",
                      str(out_dir / "weights" / "kokoro_v1_1_zh_q8_0.gguf"), "Q8_0", q8_policy)

    if args.action in ("all", "v1.0"):
        convert_model(Path(args.v10_src), "kokoro-v1_0.pth", "af_heart",
                      str(out_dir / "weights" / "kokoro_v1_0_f16.gguf"), "F16", None)
        convert_model(Path(args.v10_src), "kokoro-v1_0.pth", "af_heart",
                      str(out_dir / "weights" / "kokoro_v1_0_q8_0.gguf"), "Q8_0", q8_policy)


if __name__ == "__main__":
    main()
