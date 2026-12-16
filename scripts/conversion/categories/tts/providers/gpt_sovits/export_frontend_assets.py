#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export GPT-SoVITS text-frontend dictionaries and lightweight rule/perceptron assets
into GGML-Forge's models/tts/gpt_sovits/resources/dictionaries directory.

Assets exported:
  - polyphonic.rep, polyphonic-fix.rep (Chinese polyphonic phrases)
  - cmudict.rep (Full CMU Pronouncing Dictionary)
  - namedict.rep (Converted from namedict_cache.pickle)
  - homographs.en (from g2p_en)
  - wordsegment/unigrams.txt, wordsegment/bigrams.txt (from wordsegment)
  - pos_tagger_en.bin (Compact binary NLTK averaged_perceptron_tagger_eng)
"""

import argparse
import importlib.util
import json
import os
import pickle
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
from typing import Optional


def _find_repository_root(path: Path) -> Path:
    for candidate in (path, *path.parents):
        if (candidate / "CMakeLists.txt").is_file() and (candidate / "models").is_dir():
            return candidate
    raise RuntimeError(f"cannot locate repository root from {path}")


def _find_package_dir(pkg_name: str) -> Optional[Path]:
    spec = importlib.util.find_spec(pkg_name)
    if spec and spec.origin:
        return Path(spec.origin).resolve().parent
    return None


def _export_namedict(pickle_path: Path, dst_path: Path) -> int:
    with open(pickle_path, "rb") as f:
        namedict = pickle.load(f)
    count = 0
    with open(dst_path, "w", encoding="utf-8", newline="\n") as out:
        for word in sorted(namedict.keys()):
            prons = namedict[word]
            if not prons or not prons[0]:
                continue
            w = word.strip().lower()
            if not w:
                continue
            out.write(f"{w} {' '.join(prons[0])}\n")
            count += 1
    return count


def _export_pos_tagger(tagger_dir: Path, dst_path: Path) -> dict:
    with open(tagger_dir / "averaged_perceptron_tagger_eng.classes.json", "r", encoding="utf-8") as f:
        classes = sorted(json.load(f))
    class_to_id = {c: i for i, c in enumerate(classes)}

    with open(tagger_dir / "averaged_perceptron_tagger_eng.tagdict.json", "r", encoding="utf-8") as f:
        tagdict = json.load(f)

    with open(tagger_dir / "averaged_perceptron_tagger_eng.weights.json", "r", encoding="utf-8") as f:
        weights = json.load(f)

    with open(dst_path, "wb") as out:
        out.write(b"PTAG")
        out.write(struct.pack("<I", 1))

        # Classes (sorted ascending for deterministic tie-breaking matching Python max())
        out.write(struct.pack("<I", len(classes)))
        for c in classes:
            cb = c.encode("utf-8")
            out.write(struct.pack("<H", len(cb)))
            out.write(cb)

        # Tagdict
        valid_tags = [(w, class_to_id[c]) for w, c in sorted(tagdict.items()) if c in class_to_id]
        out.write(struct.pack("<I", len(valid_tags)))
        for w, cid in valid_tags:
            wb = w.encode("utf-8")
            out.write(struct.pack("<H", len(wb)))
            out.write(wb)
            out.write(struct.pack("<H", cid))

        # Weights
        out.write(struct.pack("<I", len(weights)))
        for feat in sorted(weights.keys()):
            fb = feat.encode("utf-8")
            items = [(class_to_id[c], float(val)) for c, val in weights[feat].items() if c in class_to_id]
            out.write(struct.pack("<H", len(fb)))
            out.write(fb)
            out.write(struct.pack("<H", len(items)))
            for cid, val in items:
                out.write(struct.pack("<Hf", cid, val))

    return {
        "classes": len(classes),
        "tagdict": len(valid_tags),
        "features": len(weights),
        "bytes": dst_path.stat().st_size,
    }


def main():
    repo_root = _find_repository_root(Path(__file__).resolve())
    default_dst = repo_root / "models" / "tts" / "gpt_sovits" / "resources" / "dictionaries"

    parser = argparse.ArgumentParser(description="Export GPT-SoVITS frontend assets.")
    parser.add_argument(
        "--upstream-root",
        default=r"D:\Projects\Research\Speech\GPT-SoVITS-main",
        help="Path to upstream GPT-SoVITS repository",
    )
    parser.add_argument(
        "--dst-dict-dir",
        default=str(default_dst),
        help="Destination dictionary directory",
    )
    args = parser.parse_args()

    upstream_text = Path(args.upstream_root) / "GPT_SoVITS" / "text"
    dst_dir = Path(args.dst_dict_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    # 1. Chinese polyphonic dictionaries
    for name in ("polyphonic.rep", "polyphonic-fix.rep"):
        src = upstream_text / "g2pw" / name
        shutil.copy2(src, dst_dir / name)
        print(f"Copied {name}: {(dst_dir / name).stat().st_size} bytes")

    # 2. English cmudict.rep and namedict.rep
    shutil.copy2(upstream_text / "cmudict.rep", dst_dir / "cmudict.rep")
    print(f"Copied cmudict.rep: {(dst_dir / 'cmudict.rep').stat().st_size} bytes")

    name_count = _export_namedict(upstream_text / "namedict_cache.pickle", dst_dir / "namedict.rep")
    print(f"Exported namedict.rep: {name_count} entries, {(dst_dir / 'namedict.rep').stat().st_size} bytes")

    # 3. homographs.en from g2p_en
    g2p_en_dir = _find_package_dir("g2p_en")
    if g2p_en_dir is None:
        raise RuntimeError("Python package 'g2p_en' not found in current environment")
    shutil.copy2(g2p_en_dir / "homographs.en", dst_dir / "homographs.en")
    print(f"Copied homographs.en: {(dst_dir / 'homographs.en').stat().st_size} bytes")

    # 4. wordsegment frequency tables
    ws_dir = _find_package_dir("wordsegment")
    if ws_dir is None:
        raise RuntimeError("Python package 'wordsegment' not found in current environment")
    ws_dst = dst_dir / "wordsegment"
    ws_dst.mkdir(parents=True, exist_ok=True)
    for name in ("unigrams.txt", "bigrams.txt"):
        shutil.copy2(ws_dir / name, ws_dst / name)
        print(f"Copied wordsegment/{name}: {(ws_dst / name).stat().st_size} bytes")

    # 5. NLTK PerceptronTagger
    import nltk
    tagger_dir = Path(nltk.data.find("taggers/averaged_perceptron_tagger_eng"))
    stats = _export_pos_tagger(tagger_dir, dst_dir / "pos_tagger_en.bin")
    print(f"Exported pos_tagger_en.bin: {stats}")

    # 6. G2PW monophonic table & s2tw mapping
    g2pw_dir = upstream_text / "G2PWModel"
    b2p_path = g2pw_dir / "bopomofo_to_pinyin_wo_tune_dict.json"
    mono_path = g2pw_dir / "MONOPHONIC_CHARS.txt"
    if b2p_path.is_file() and mono_path.is_file():
        b2p = json.loads(b2p_path.read_text(encoding="utf-8"))
        non_monophonic = {"似", "攢"}
        mono_entries = {}
        for line in mono_path.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            ch, bopo = parts[0], parts[1].strip()
            if ch in non_monophonic or len(bopo) < 2:
                continue
            tone = bopo[-1]
            py_base = b2p.get(bopo[:-1])
            if py_base and tone in "12345":
                mono_entries[ch] = py_base + tone
        out_mono = dst_dir / "g2pw_monophonic.txt"
        with open(out_mono, "w", encoding="utf-8", newline="\n") as out:
            for ch in sorted(mono_entries.keys()):
                out.write(f"{ch}\t{mono_entries[ch]}\n")
        print(f"Exported g2pw_monophonic.txt: {len(mono_entries)} entries, {out_mono.stat().st_size} bytes")

    import opencc
    opencc_root = Path(opencc.__file__).resolve().parent
    opencc_dict_exe = opencc_root / "clib" / "bin" / "opencc_dict.exe"
    opencc_share = opencc_root / "clib" / "share" / "opencc"
    if opencc_dict_exe.is_file():
        def _dump_ocd2(name: str) -> dict[str, str]:
            with tempfile.TemporaryDirectory() as td:
                txt_path = Path(td) / f"{name}.txt"
                subprocess.run(
                    [str(opencc_dict_exe), "-i", str(opencc_share / f"{name}.ocd2"),
                     "-o", str(txt_path), "-f", "ocd2", "-t", "text"],
                    check=True,
                )
                mapping: dict[str, str] = {}
                for raw_line in txt_path.read_text(encoding="utf-8").splitlines():
                    if "\t" not in raw_line:
                        continue
                    src, rhs = raw_line.split("\t", 1)
                    cand = rhs.split(" ")[0]
                    if len(src) == len(cand) and src:
                        mapping[src] = cand
                return mapping

        tw_variants = _dump_ocd2("TWVariants")
        st_chars = _dump_ocd2("STCharacters")
        st_phrases = _dump_ocd2("STPhrases")

        # Merge STCharacters + STPhrases (phrases override), then apply TWVariants char-by-char
        merged_st = {**st_chars, **st_phrases}
        s2tw_map: dict[str, str] = {}
        for k, v in tw_variants.items():
            if len(k) == len(v):
                s2tw_map[k] = v
        for src, dst in merged_st.items():
            tw_dst = "".join(tw_variants.get(c, c) for c in dst)
            if len(src) == len(tw_dst):
                s2tw_map[src] = tw_dst

        # Prune pure identity entries unless a proper substring/char transforms under s2tw_map
        char_changes = {k for k, v in s2tw_map.items() if len(k) == 1 and k != v}
        final_s2tw = {}
        for src, dst in s2tw_map.items():
            if src != dst or any(ch in char_changes for ch in src):
                final_s2tw[src] = dst

        # Sanity check greedy longest-match vs OpenCC("s2tw")
        max_len = max(len(k) for k in final_s2tw)
        def _greedy_s2tw(text: str) -> str:
            out = []
            i = 0
            while i < len(text):
                matched = False
                for l in range(min(max_len, len(text) - i), 0, -1):
                    sub = text[i : i + l]
                    if sub in final_s2tw:
                        out.append(final_s2tw[sub])
                        i += l
                        matched = True
                        break
                if not matched:
                    out.append(text[i])
                    i += 1
            return "".join(out)

        cc = opencc.OpenCC("s2tw")
        for sample in (
            "我去银行取钱，然后步行回家。",
            "我喜欢听音乐，因为音乐让我很快乐。",
            "他长大了，头发还不够长。发展皇后以后干嘛里面复杂",
        ):
            assert _greedy_s2tw(sample) == cc.convert(sample), f"s2tw mismatch on {sample}"

        out_s2tw = dst_dir / "s2tw.txt"
        with open(out_s2tw, "w", encoding="utf-8", newline="\n") as out:
            for src in sorted(final_s2tw.keys()):
                out.write(f"{src}\t{final_s2tw[src]}\n")
        print(f"Exported s2tw.txt: {len(final_s2tw)} entries, {out_s2tw.stat().st_size} bytes")

    # 7. Cantonese (yue) ToJyutping trie dictionary
    import ToJyutping
    import ToJyutping.Trie as tt

    jyutping_entries: dict[str, str] = {}

    def _walk_jp(node, prefix: str) -> None:
        if node.v:
            jyutping_entries[prefix] = str(node.v[0])
        for ch, child in node.items():
            _walk_jp(child, prefix + ch)

    _walk_jp(tt.root, "")
    out_yue = dst_dir / "jyutping_dict.txt"
    with open(out_yue, "w", encoding="utf-8", newline="\n") as out:
        for k in sorted(jyutping_entries.keys()):
            out.write(f"{k}\t{jyutping_entries[k]}\n")
    print(f"Exported jyutping_dict.txt: {len(jyutping_entries)} entries, {out_yue.stat().st_size} bytes")

    # Sanity check greedy longest-match vs ToJyutping.get_jyutping_list
    max_jp_len = max(len(k) for k in jyutping_entries)

    def _greedy_jyutping(s: str) -> list[tuple[str, str | None]]:
        res = []
        i = 0
        while i < len(s):
            matched = False
            for l in range(min(max_jp_len, len(s) - i), 0, -1):
                sub = s[i : i + l]
                val = jyutping_entries.get(sub)
                if val is not None:
                    syls = val.split(" ")
                    if len(syls) == l:
                        for ch, syl in zip(sub, syls):
                            res.append((ch, syl))
                    else:
                        res.append((sub, val))
                    i += l
                    matched = True
                    break
            if not matched:
                res.append((s[i], None))
                i += 1
        return res

    for sample in ("佢个锄头太短啦.", "我哋去饮茶好唔好?", "银行同埋步行"):
        assert _greedy_jyutping(sample) == ToJyutping.get_jyutping_list(sample), f"jyutping mismatch on {sample}"

    # 8. Korean (ko) g2pk2 idioms & phonological table
    g2pk2_dir = _find_package_dir("g2pk2")
    if g2pk2_dir is None:
        raise RuntimeError("Python package 'g2pk2' not found in current environment")
    shutil.copy2(g2pk2_dir / "idioms.txt", dst_dir / "ko_idioms.txt")
    shutil.copy2(g2pk2_dir / "table.csv", dst_dir / "ko_table.csv")
    print(
        f"Copied ko_idioms.txt ({(dst_dir / 'ko_idioms.txt').stat().st_size} bytes), "
        f"ko_table.csv ({(dst_dir / 'ko_table.csv').stat().st_size} bytes)"
    )

    # 9. Japanese (ja) compact lexicon extracted from OpenJTalk sys.dic + ja_userdic/userdict.csv
    import array
    from collections import defaultdict
    import pyopenjtalk

    dic_dir = Path(pyopenjtalk.OPEN_JTALK_DICT_DIR.decode("utf-8"))
    with open(dic_dir / "sys.dic", "rb") as f:
        hdr = f.read(72)
        _magic, _ver, _dtype, _lexsize, _lsize, _rsize, dsize, tsize, fsize, _dummy = struct.unpack("<10I", hdr[:40])
        da_bytes = f.read(dsize)
        tok_bytes = f.read(tsize)
        feat_bytes = f.read(fsize)

    da_count = dsize // 8
    raw_i = array.array("i")
    raw_i.frombytes(da_bytes)
    raw_u = array.array("I")
    raw_u.frombytes(da_bytes)

    children = defaultdict(list)
    for p in range(1, da_count):
        base_p = raw_i[2 * p]
        chk = raw_u[2 * p + 1]
        if base_p == 0 and chk == 0:
            continue
        b_signed = chk if chk < 0x80000000 else chk - 0x100000000
        diff = p - b_signed
        if diff == 0 and base_p < 0:
            children[chk].append((-1, -base_p - 1))
        elif 1 <= diff <= 256:
            children[chk].append((diff - 1, p))

    core_func_words = {
        "は", "へ", "を", "が", "に", "で", "と", "も", "の", "か", "ね", "よ", "や", "わ", "さ", "ぞ", "ぜ",
        "から", "まで", "だけ", "ほど", "より", "けど", "けれど", "ので", "のに", "ば", "て", "って",
        "です", "ます", "ました", "ません", "ましょう", "ない", "た", "だ",
    }

    def _map_pos_tag(pos1: str, pos2: str) -> str:
        if pos1 == "助詞":
            return "P"
        if pos1 == "助動詞":
            return "A"
        if pos1 == "名詞" and pos2 == "接尾":
            return "S"
        if pos1 in ("動詞", "形容詞"):
            return "V"
        return "N"

    ja_raw: dict[str, tuple[tuple[int, int], tuple[str, int, str, str, int, str, str]]] = {}
    stack = [(raw_u[0], bytearray())]
    while stack:
        b_u, buf = stack.pop()
        for ch, target in children.get(b_u, ()):
            if ch == -1:
                surf = buf.decode("utf-8", "ignore")
                if not surf or "\t" in surf or "\n" in surf:
                    continue
                tok_idx = target >> 8
                tok_len = target & 0xFF
                for t in range(tok_idx, tok_idx + tok_len):
                    _lc, _rc, _posid, wcost, foff, _comp = struct.unpack_from("<HHHhII", tok_bytes, t * 16)
                    fend = feat_bytes.index(b"\x00", foff)
                    parts = feat_bytes[foff:fend].decode("utf-8", "ignore").split(",")
                    if len(parts) < 10:
                        continue
                    pos1, pos2 = parts[0], parts[1]
                    pron = parts[8] if parts[8] != "*" else (parts[7] if parts[7] != "*" else "")
                    if not pron or pron == "*":
                        continue
                    acc_parts = []
                    for ap in parts[9].split(":"):
                        try:
                            acc_parts.append(str(int(ap.split("/")[0])))
                        except ValueError:
                            acc_parts.append("0")
                    acc = ":".join(acc_parts) if acc_parts else "0"
                    chain_rule = parts[10] if len(parts) > 10 and parts[10] else "*"
                    is_func = 1 if (surf in core_func_words and pos1 in ("助詞", "助動詞")) else 0
                    priority = (0 if is_func else 1, wcost)
                    cur = ja_raw.get(surf)
                    if cur is None or priority < cur[0]:
                        ja_raw[surf] = (priority, (pron, acc, _map_pos_tag(pos1, pos2), chain_rule, wcost, pos1, pos2))
            else:
                stack.append((raw_u[2 * target], buf + bytes([ch])))

    ja_entries: dict[str, tuple[str, int, str, str, int]] = {}
    for surf, (_prio, (pron, acc, pos_tag, chain_rule, wcost, pos1, pos2)) in ja_raw.items():
        is_proper = (pos1 == "名詞" and pos2 == "固有名詞")
        keep = (
            (wcost <= 4800 if is_proper else wcost <= 6100)
            or (pos1 in ("形容詞", "動詞") and len(surf) <= 3 and wcost <= 7200)
            or pos1 in ("助詞", "助動詞", "感動詞", "接続詞", "連体詞", "接頭詞")
            or (pos1 == "名詞" and pos2 in ("接尾", "数", "代名詞", "非自立", "副詞可能"))
            or len(surf) == 1
        )
        if keep:
            ja_entries[surf] = (pron, acc, pos_tag, chain_rule, wcost)

    # Overlay upstream ja_userdic entries (prefer lowest cost / explicit entries that aren't malformed)
    userdic_csv = upstream_text / "ja_userdic" / "userdict.csv"
    if userdic_csv.is_file():
        for raw_line in userdic_csv.read_text(encoding="utf-8").splitlines():
            parts = raw_line.split(",")
            if len(parts) < 14:
                continue
            surf = parts[0].strip()
            if not surf or "\t" in surf or any(ord(c) >= 0xFF01 and ord(c) <= 0xFF5E for c in surf):
                # Skip fullwidth ASCII proper-noun bloat in userdict.csv (already handled by ASCII G2P / lowercase)
                continue
            try:
                wcost = int(parts[3])
            except ValueError:
                continue
            pos1, pos2 = parts[4], parts[5]
            pron = parts[12] if parts[12] != "*" else parts[11]
            if not pron or pron == "*":
                continue
            acc_parts = []
            for ap in parts[13].split(":"):
                try:
                    acc_parts.append(str(int(ap.split("/")[0])))
                except ValueError:
                    acc_parts.append("0")
            acc = ":".join(acc_parts) if acc_parts else "0"
            chain_rule = parts[14] if len(parts) > 14 and parts[14] else "*"
            prev = ja_entries.get(surf)
            if prev is None or wcost < prev[4]:
                ja_entries[surf] = (pron, acc, _map_pos_tag(pos1, pos2), chain_rule, wcost)

    out_ja = dst_dir / "ja_dict.txt"
    with open(out_ja, "w", encoding="utf-8", newline="\n") as out:
        for surf in sorted(ja_entries.keys()):
            pron, acc, pos_tag, chain_rule, wcost = ja_entries[surf]
            out.write(f"{surf}\t{pron}\t{acc}\t{pos_tag}\t{chain_rule}\t{wcost}\n")
    print(f"Exported ja_dict.txt: {len(ja_entries)} entries, {out_ja.stat().st_size} bytes")


if __name__ == "__main__":
    main()
