import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
PROVIDER_DIR = ROOT / "scripts" / "conversion" / "categories" / "tts" / "providers" / "gpt_sovits"
sys.path.insert(0, str(PROVIDER_DIR))
spec = importlib.util.spec_from_file_location("gpt_sovits_process", PROVIDER_DIR / "process.py")
process = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(process)


class ProviderCheckpointTest(unittest.TestCase):
    def test_checkpoint_names_map_to_canonical_module_paths(self):
        self.assertEqual(
            process.map_bert_key("bert.encoder.layer.3.attention.self.query.weight"),
            "encoder.layers.3.self_attn.q_proj.weight",
        )
        self.assertEqual(
            process.map_hubert_key("feature_extractor.conv_layers.2.conv.weight"),
            "feature_extractor.layers.2.weight",
        )
        self.assertEqual(
            process.map_t2s_key("h.layers.1.linear1.weight"),
            "decoder.layers.1.ffn.w1.weight",
        )
        self.assertIsNone(process.map_bert_key("bert.encoder.layer.22.output.dense.weight"))

    def test_vits_checkpoint_names_map_to_canonical_module_paths(self):
        self.assertEqual(
            process.map_vits_key("enc_p.ssl_proj.weight", "v3"),
            "semantic.ssl_projection.weight",
        )
        self.assertEqual(
            process.map_vits_key("dec.ups.2.0.weight", "v3"),
            "generator.upsample.2.weight",
        )
        self.assertEqual(
            process.map_vits_key("cfm.estimator.transformer_blocks.3.attn.to_q.weight", "v3"),
            "estimator.transformer_blocks.3.attn.q_proj.weight",
        )
        self.assertEqual(
            process.map_vits_key("cfm.estimator.transformer_blocks.3.attn.to_q.weight", "v5dev"),
            "estimator.transformer_blocks.3.attn.q_proj.weight",
        )
        self.assertEqual(
            process.map_vits_key("cfm.estimator.d_embed.time_mlp.0.weight", "v4"),
            "estimator.delta_embedding.first.weight",
        )
        self.assertIsNone(process.map_vits_key("cfm.estimator.d_embed.time_mlp.0.weight", "v5dev"))
        self.assertIsNone(process.map_vits_key("cfm.estimator.d_embed.time_mlp.0.weight", "v5turbo"))
        self.assertIsNone(process.map_vits_key("linear_mel.weight", "v3"))

    def test_v5_contracts_and_t2s_family(self):
        self.assertEqual(process.t2s_family_for_version("v5dev"), 3)
        self.assertEqual(process.t2s_family_for_version("v5turbo"), 3)
        self.assertEqual(process.VITS_ARTIFACT_CONTRACTS["v5dev"]["api_version"], 5)
        self.assertEqual(process.VITS_ARTIFACT_CONTRACTS["v5dev"]["default_steps"], 32)
        self.assertAlmostEqual(process.VITS_ARTIFACT_CONTRACTS["v5dev"]["default_cfg_rate"], 1.30)
        self.assertEqual(process.VITS_ARTIFACT_CONTRACTS["v5turbo"]["api_version"], 5)
        self.assertEqual(process.VITS_ARTIFACT_CONTRACTS["v5turbo"]["default_steps"], 4)
        self.assertAlmostEqual(process.VITS_ARTIFACT_CONTRACTS["v5turbo"]["default_cfg_rate"], 0.0)

    def test_loads_legacy_utils_hparams_without_source_repository(self):
        legacy_utils = types.ModuleType("utils")
        legacy_hparams = type("HParams", (), {"__module__": "utils"})
        legacy_utils.HParams = legacy_hparams
        sys.modules["utils"] = legacy_utils
        try:
            config = legacy_hparams()
            config.model = legacy_hparams()
            config.model.n_heads = 4
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "legacy.pth"
                torch.save({"weight": {"value": torch.ones(1)}, "config": config}, path)
                del sys.modules["utils"]

                state_dict, checkpoint = process.load_checkpoint_with_metadata(str(path))

            self.assertEqual(state_dict["value"].item(), 1.0)
            self.assertEqual(checkpoint["config"].model.n_heads, 4)
            self.assertNotIn("utils", sys.modules)
        finally:
            sys.modules.pop("utils", None)

    def test_folds_weight_norm_along_output_dimension(self):
        v = torch.arange(1, 13, dtype=torch.float32).reshape(3, 2, 2)
        g = torch.tensor([2.0, 3.0, 4.0]).reshape(3, 1, 1)
        state = {"layer.weight_g": g, "layer.weight_v": v}

        self.assertEqual(process.fold_weight_norm_parameters(state), 1)

        expected = g * v / torch.linalg.vector_norm(v, dim=(1, 2), keepdim=True)
        torch.testing.assert_close(state["layer.weight"], expected)
        self.assertNotIn("layer.weight_g", state)
        self.assertNotIn("layer.weight_v", state)

    def test_folds_hubert_weight_norm_along_kernel_dimension(self):
        v = torch.arange(1, 25, dtype=torch.float32).reshape(3, 2, 4)
        g = torch.tensor([1.0, 2.0, 3.0, 4.0]).reshape(1, 1, 4)
        state = {"pos_conv.weight_g": g, "pos_conv.weight_v": v}

        self.assertEqual(process.fold_weight_norm_parameters(state), 1)

        expected = g * v / torch.linalg.vector_norm(v, dim=(0, 1), keepdim=True)
        torch.testing.assert_close(state["pos_conv.weight"], expected)

    def test_materializes_snake_parameters_from_log_space(self):
        state = {
            "dec.resblocks.0.activations.0.act.alpha": torch.log(torch.tensor([2.0, 3.0])),
            "dec.resblocks.0.activations.0.act.beta": torch.log(torch.tensor([4.0, 5.0])),
            "unrelated.alpha": torch.tensor([7.0]),
        }

        self.assertEqual(process.exponentiate_snake_parameters(state), 2)
        torch.testing.assert_close(
            state["dec.resblocks.0.activations.0.act.alpha"], torch.tensor([2.0, 3.0])
        )
        torch.testing.assert_close(state["unrelated.alpha"], torch.tensor([7.0]))

    def test_materializes_alias_free_filters_per_channel(self):
        state = {
            "block.act.alpha": torch.ones(3),
            "block.upsample.filter": torch.tensor([1.0, 2.0]),
            "block.downsample.lowpass.filter": torch.tensor([3.0, 4.0]),
        }

        self.assertEqual(process.materialize_alias_free_filters(state), 2)
        self.assertEqual(tuple(state["block.upsample.filter_repeated"].shape), (3, 1, 2))
        self.assertEqual(tuple(state["block.downsample.filter_repeated"].shape), (3, 1, 2))
        self.assertNotIn("block.upsample.filter", state)
        self.assertNotIn("block.downsample.lowpass.filter", state)

    def test_folds_speaker_encoder_batch_norm_into_conv2d(self):
        state = {
            "conv.weight": torch.arange(1, 9, dtype=torch.float32).reshape(2, 1, 2, 2),
            "conv.bias": torch.tensor([0.5, -0.5]),
            "bn.weight": torch.tensor([2.0, 3.0]),
            "bn.bias": torch.tensor([0.25, -0.25]),
            "bn.running_mean": torch.tensor([1.0, 2.0]),
            "bn.running_var": torch.tensor([4.0, 9.0]),
        }
        weight, bias = process.fold_conv_batch_norm(state, "conv", "bn")
        scale = state["bn.weight"] / torch.sqrt(state["bn.running_var"] + 1e-5)
        torch.testing.assert_close(weight, state["conv.weight"] * scale.reshape(-1, 1, 1, 1))
        torch.testing.assert_close(
            bias, (state["conv.bias"] - state["bn.running_mean"]) * scale + state["bn.bias"])

    def test_speaker_encoder_topology_maps_all_stages(self):
        state = {
            "layer1.0.shortcut.0.weight": torch.ones(1),
            "layer2.0.shortcut.0.weight": torch.ones(1),
            "layer3.0.shortcut.0.weight": torch.ones(1),
            "layer4.0.shortcut.0.weight": torch.ones(1),
        }
        entries = process.speaker_encoder_convolutions(state)
        targets = {target for _, _, target in entries}
        self.assertIn("input", targets)
        self.assertIn("stage1.blocks.0.shortcut", targets)
        self.assertIn("stage3.blocks.5.fusions.2.second", targets)
        self.assertIn("stage4.blocks.2.output", targets)
        self.assertIn("output_fusion.second", targets)

    def test_g2p_en_names_map_to_canonical_module_paths(self):
        self.assertEqual(process.map_g2p_en_key("enc_emb"), "enc_emb.weight")
        self.assertEqual(process.map_g2p_en_key("enc_w_ih"), "enc_gru.ih.weight")
        self.assertEqual(process.map_g2p_en_key("enc_b_hh"), "enc_gru.hh.bias")
        self.assertEqual(process.map_g2p_en_key("dec_w_hh"), "dec_gru.hh.weight")
        self.assertEqual(process.map_g2p_en_key("fc_b"), "fc.bias")
        self.assertIsNone(process.map_g2p_en_key("unknown_key"))

    def test_g2pw_mapping_and_lossless_sparse_descriptors(self):
        import numpy as np
        self.assertEqual(
            process.map_g2pw_bert_key("bert.embeddings.word_embeddings.weight"),
            "word_embeddings.weight",
        )
        self.assertEqual(
            process.map_g2pw_bert_key("bert.encoder.layer.11.output.dense.weight"),
            "encoder.layers.11.ffn.w2.weight",
        )
        self.assertIsNone(process.map_g2pw_bert_key("bert.encoder.layer.12.output.dense.weight"))

        poly_clean = [("行", "ㄏㄤ2"), ("行", "ㄒㄧㄥ2"), ("重", "ㄔㄨㄥ2"), ("重", "ㄓㄨㄥ4")]
        b2p = {"ㄏㄤ": "hang", "ㄒㄧㄥ": "xing", "ㄔㄨㄥ": "chong", "ㄓㄨㄥ": "zhong"}
        desc_bias = np.zeros((1, 4), dtype=np.float32)
        char_desc = np.ones((2, 4), dtype=np.float32) * 0.5
        sec_desc = np.zeros((2 * 11, 4), dtype=np.float32)
        sec_desc[0 * 11 + 3, 0] = 1.5
        sparse = process.build_g2pw_sparse_descriptors(
            poly_clean, b2p, desc_bias, char_desc, sec_desc, num_pos=11
        )
        self.assertEqual(sparse["polyphonic_chars"], ["行", "重"])
        self.assertEqual(sparse["char_offsets"].tolist(), [0, 2, 4])
        self.assertEqual(sparse["descriptor_weights"].shape, (4, 11))
        expected = 1.0 / (1.0 + np.exp(-2.0))
        self.assertAlmostEqual(float(sparse["descriptor_weights"][0, 3]), expected, places=5)


if __name__ == "__main__":
    unittest.main()
