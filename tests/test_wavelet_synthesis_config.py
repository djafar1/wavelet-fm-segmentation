"""Finite Wavelet route/protocol bindings and historical checkpoint compatibility."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config import (WAVELET_SYNTHESIS_ARCHITECTURES, experiment_settings, load_config,
                    merge_config, relocate_config, saved_config, validate_config)


def route(architecture="a_cnn_b_early", **overrides):
    return load_config(ROOT / f"configs/wavelet_synthesis_{architecture}.yaml", overrides=overrides)


def protocol_hash(config):
    return hashlib.sha256(json.dumps(experiment_settings(config), sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


class WaveletSynthesisConfigTests(unittest.TestCase):
    def test_exact_twelve_routes_two_seed_inventory_and_fixed_recipe(self):
        expected = {
            "rgb448", "ll224_early", "ll224_late",
            "a_cnn_a_early", "a_cnn_a_late", "a_cnn_b_early", "a_cnn_b_late",
            "a_cnn_c_early", "a_cnn_c_late", "b_cnn_a_idwt", "b_cnn_b_idwt", "b_cnn_c_idwt",
        }
        self.assertEqual(set(WAVELET_SYNTHESIS_ARCHITECTURES), expected)
        self.assertEqual(len(WAVELET_SYNTHESIS_ARCHITECTURES), 12)
        paths = set(ROOT.glob("configs/wavelet_synthesis_*.yaml")) - {ROOT / "configs/wavelet_synthesis_common.yaml"}
        self.assertEqual({p.stem.removeprefix("wavelet_synthesis_") for p in paths}, expected)
        identities = set()
        for architecture in expected:
            for seed in (0, 1):
                with self.subTest(architecture=architecture, seed=seed):
                    config = route(architecture, training={"seed": seed})
                    rgb = architecture == "rgb448"
                    ll = architecture.startswith("ll224_")
                    self.assertEqual(config["architecture_id"], architecture)
                    self.assertEqual(config["study_version"], "wavelet_synthesis_v1")
                    self.assertEqual(config["method"], "baseline" if rgb else "ll_only" if ll else "wavelet")
                    self.assertEqual(config["backbone_size"], [448, 448] if rgb else [224, 224])
                    self.assertEqual(config["working_size"], [448, 448])
                    self.assertEqual(config["feature_layers"], [2, 5, 8, 11])
                    self.assertEqual(config["detail_encoder"], "none" if rgb or ll else "cnn_" + architecture[6])
                    self.assertEqual(config["detail_size"], None if rgb or ll else [224, 224])
                    self.assertEqual(config["synthesis_family"], "none" if rgb else "idwt" if architecture.startswith("b_") else "transpose")
                    self.assertEqual(config["reduction_stage"], "late_grouped" if architecture.endswith("late") else "early")
                    self.assertEqual(config["normalization_policy"], "rgb01_dino_once_v1" if rgb else "canonical_allbands01_v1")
                    self.assertEqual(config["preprocessing"], {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]})
                    self.assertEqual(config["training"]["epochs"], 200)
                    self.assertEqual(config["training"]["batch_size"], 8)
                    self.assertEqual(config["training"]["precision"], "bf16")
                    self.assertEqual(config["training"]["selection_metric"], "dice_gt_positive")
                    self.assertEqual(config["training"]["lr"], 3e-4)
                    self.assertEqual(config["training"]["component_lrs"]["backbone"], 1e-4)
                    self.assertEqual(config["training"]["min_lr"] / config["training"]["lr"], 1 / 300)
                    self.assertEqual(config["lora"], {"rank": 8, "alpha": 16, "dropout": 0.0, "blocks": None})
                    self.assertFalse(config["distillation"]["enabled"])
                    self.assertEqual(config["boundary_aux"]["coefficient"], 0)
                    identities.add(protocol_hash(config))
        self.assertEqual(len(identities), 24)

    def test_invalid_new_route_and_training_mutations_are_rejected(self):
        invalid = [
            {"study_version": "wavelet_synthesis_v2"}, {"architecture_id": "new_search_arm"},
            {"architecture_id": []}, {"normalization_policy": "legacy"},
            {"normalization_policy": "rgb01_dino_once_v1"},
            {"method": "rgb_detail"}, {"synthesis_family": "attention_pixelshuffle"},
            {"synthesis_family": "idwt"}, {"detail_encoder": "resnet18"},
            {"detail_encoder": "cnn_c"}, {"detail_encoder": "none"},
            {"hf_readout": "shared"}, {"hf_readout": "direct"},
            {"reduction_stage": "late_grouped"}, {"detail_execution": "prefix"},
            {"detail_level": 3}, {"detail_readout": "fine_context"}, {"fusion": "gated_cross_attention"},
            {"refinement": {"gated": True}}, {"refinement": {"kind": "local"}},
            {"boundary_aux": {"coefficient": 0.1, "pos_weight": 2, "target_convention": "original_image_domain_v1"}},
            {"distillation": {"enabled": True}}, {"backbone": "meddinov3"},
            {"preprocessing": {"mean": None, "std": None}},
            {"preprocessing": {"mean": [0, 0, 0], "std": [1, 1, 1]}},
            {"training": {"seed": 2}}, {"training": {"seed": True}},
            {"training": {"epochs": 2}}, {"training": {"batch_size": 4}},
            {"training": {"precision": "fp32"}}, {"training": {"lr": 1e-4}},
            {"training": {"warmup_epochs": 0}}, {"training": {"validation_every": 1}},
            {"training": {"weight_decay": 0.01}}, {"training": {"min_lr": 1e-5}},
            {"training": {"grad_clip": 0}}, {"training": {"deterministic": False}},
            {"training": {"selection_metric": "dice_nonempty"}},
            {"training": {"component_lrs": {"backbone": None}}},
            {"training": {"component_lrs": {"fusion": 1e-4}}},
            {"data": {"input_convention": "unit_float", "scale": 1}},
            {"data": {"augment": {"vertical_flip": 0.5}}},
            {"task": {"threshold": 0.4}}, {"task": {"boundary_tolerance": 3}},
            {"task": {"dice_weight": 0.5}},
        ]
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(ValueError):
                route(**override)

    def test_route_labels_cannot_silently_change_operations(self):
        for architecture in WAVELET_SYNTHESIS_ARCHITECTURES:
            config = route(architecture)
            wrong = deepcopy(config)
            wrong["reduction_stage"] = "early" if architecture.endswith("late") else "late_grouped"
            with self.subTest(architecture=architecture), self.assertRaises(ValueError):
                validate_config(wrong)
        for architecture in ("rgb448", "ll224_early", "ll224_late"):
            with self.subTest(architecture=architecture), self.assertRaises(ValueError):
                route(architecture, detail_encoder="cnn_a")
        with self.assertRaises(ValueError):
            route("rgb448", normalization_policy="canonical_allbands01_v1")

    def test_saved_config_round_trip_and_storage_relocation_keep_protocol(self):
        for architecture in WAVELET_SYNTHESIS_ARCHITECTURES:
            with self.subTest(architecture=architecture):
                config = route(architecture)
                self.assertEqual(saved_config(config), config)
                relocated = relocate_config(config, {"checkpoint": "/weights/dinov3.pth",
                    "data": {"root": "/data", "manifest": "/data/manifest.json"},
                    "output": {"root": "/runs/example"}})
                self.assertEqual(protocol_hash(config), protocol_hash(relocated))
                self.assertEqual(experiment_settings(config)["architecture_id"], architecture)
                self.assertIn("normalization_policy", experiment_settings(config))
                self.assertIn("study_version", experiment_settings(config))
        with self.assertRaises(ValueError):
            relocate_config(route(), {"normalization_policy": "legacy"})

    def test_legacy_protocol_fingerprints_are_unchanged(self):
        # Captured from every shipped legacy route before adding the study schema.
        hashes = {
            "base": "7c75505bde4401a64bcf878f34d260be955787b766a84c1e48262367b2c2d279",
            "baseline": "7c75505bde4401a64bcf878f34d260be955787b766a84c1e48262367b2c2d279",
            "ll_only": "d306e6d9ef63e497268645916bba50dd532151c7d4fd8d81d9515500845f637a",
            "refinement": "490816e120ad8f4b825baaf009ec300c9924ab3b7765c9d31313e12ec1838237",
            "rgb_detail": "5efd11e53a198423bac0e728b6f4cf5917ec6db8dfa0d517da8bf959799ffd66",
            "segdino_v2": "e19b2f9b63c330b175e4da484e82c8dc6d853a5baf0066c4532d06ff022d7533",
            "wavelet": "b2ecbd75f835fa7dcc8e7d2abf2290441ede33f2918f364f76a2fa75134fda96",
            "segdino_hf_projector_common": "27e6511781e65979d4f4d1f85dfa5eab385cf68529f994748fc9bf2384468677",
            "segdino_hf_projector_a_direct_early": "388692e1490cd76eaa5a8a4ec7fda67e3292bc5593c245b6caf7f5721530aa63",
            "segdino_hf_projector_b_shared_early": "2ffe3226d87d6f8bbb0e1b09e3d5054dafd9fd7c6b632aafcc427673052cfc0a",
            "segdino_hf_projector_c_direct_late": "49456c422d84994aa7146368b590d5c90b4988e45bf05852c4c6ec99a5fd7fe8",
            "segdino_hf_projector_d_shared_late": "e6d1fb5141a62a6b7030d7b54d948902dec2a023d2c799b161d89cde3fe93c49",
            "segdino_hf_projector_e_separate_late": "b16d5d7b17c8a2cd77e4f3d9d21b707b079723b589ed4214e3c6d952dee984b2",
        }
        for name, expected in hashes.items():
            with self.subTest(name=name):
                config = load_config(ROOT / f"configs/{name}.yaml")
                self.assertEqual(protocol_hash(config), expected)
                old_saved = deepcopy(config)
                for key in ("study_version", "architecture_id", "normalization_policy"):
                    old_saved.pop(key)
                    self.assertNotIn(key, experiment_settings(config))
                self.assertEqual(protocol_hash(saved_config(old_saved)), expected)

    def test_new_options_are_not_active_for_historical_studies(self):
        for override in ({"architecture_id": "rgb448"},
                         {"normalization_policy": "canonical_allbands01_v1"},
                         {"detail_encoder": "cnn_a"}, {"detail_encoder": "none"}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                load_config(ROOT / "configs/base.yaml", overrides=override)

    def test_technical_device_and_storage_choices_do_not_change_fixed_schedule(self):
        config = route(training={"device": "cpu"}, data={"workers": 0})
        self.assertEqual(config["training"]["epochs"], 200)
        self.assertEqual(config["training"]["precision"], "bf16")
        explicit = deepcopy(config)
        explicit["training"]["component_lrs"]["fusion"] = None
        self.assertEqual(validate_config(explicit)["training"]["lr"], 3e-4)
        with self.assertRaises(ValueError):
            merge_config(config, {"unregistered_normalizer": True})


if __name__ == "__main__":
    unittest.main()
