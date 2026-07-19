"""Static and provenance tests for the fail-closed Minecraft V4.1 design."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import run_minecraft_collection_v4 as v4
import run_minecraft_collection_v4_1 as v41
import verify_v41_frozen_training as frozen_verify


class MinecraftCollectionV41DesignTest(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("cv2"), "cv2 is in the project venv")
    def test_mask_artifact_must_equal_receipt_bound_rgb_recomputation(self) -> None:
        import numpy as np
        from PIL import Image

        with tempfile.TemporaryDirectory(prefix="v41_mask_test_", dir=v41.ROOT / "outputs") as tmp:
            root = Path(tmp)
            intact = np.zeros((360, 640, 3), dtype=np.uint8)
            destroyed = intact.copy()
            destroyed[100:200, 200:300] = 96
            intact_path = root / "intact.png"
            destroyed_path = root / "destroyed.png"
            mask_path = root / "mask.png"
            Image.fromarray(intact, mode="RGB").save(intact_path)
            Image.fromarray(destroyed, mode="RGB").save(destroyed_path)
            expected, _ = frozen_verify.recompute_counterfactual_mask(
                intact_path, destroyed_path, "synthetic")
            Image.fromarray(expected, mode="L").save(mask_path)
            frozen_verify.verify_pair_mask_artifact(
                mask_path, intact_path, destroyed_path, "synthetic")

            wrong = np.roll(expected, 1, axis=1)
            Image.fromarray(wrong, mode="L").save(mask_path)
            with self.assertRaisesRegex(RuntimeError, "not receipt-bound"):
                frozen_verify.verify_pair_mask_artifact(
                    mask_path, intact_path, destroyed_path, "synthetic")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is in project venv")
    def test_v41_state_schema_and_combined_latent_cache_are_executable(self) -> None:
        import torch
        import train_spatial_adapter_onpolicy_multiview as trainer

        rows = []
        for view_id in ("initial_clean", "stable_revisit"):
            for state in ("intact", "destroyed"):
                rows.append({
                    "group_id": "N00", "pair_id": f"N00_{view_id}",
                    "view_id": view_id, "state": state,
                })
        pairs, by_group = trainer.build_pairs(rows, ("N00",))
        self.assertEqual(len(pairs), 2)
        self.assertEqual(by_group, {
            "N00": ["N00_initial_clean", "N00_stable_revisit"]})
        ambiguous = copy.deepcopy(rows)
        ambiguous[0]["target_state_class"] = "destroyed"
        with self.assertRaisesRegex(ValueError, "disagree"):
            trainer.build_pairs(ambiguous, ("N00",))

        controls = {
            "format_version": 1,
            "bridge_state_schema_version": 1,
            "states": torch.zeros(64, 64, dtype=torch.float32),
            "actions": torch.zeros(64, 25, dtype=torch.float32),
            "patch_masks": torch.zeros(64, 9, 16, dtype=torch.float32),
            "latent_masks": torch.zeros(64, 18, 32, dtype=torch.float32),
        }
        combined = {
            **controls,
            "latents": torch.zeros(64, 16, 18, 32, dtype=torch.float32),
            "vae_scaling_factor": 0.07843137255,
        }
        frozen_verify.verify_combined_latent_payload(controls, combined)
        wrong = copy.deepcopy(combined)
        wrong["actions"][0, 0] = 1.0
        with self.assertRaisesRegex(RuntimeError, "bitwise bound"):
            frozen_verify.verify_combined_latent_payload(controls, wrong)
        with self.assertRaisesRegex(RuntimeError, "bitwise bound"):
            frozen_verify.verify_combined_latent_payload(
                controls, combined["latents"])

        all_groups = tuple(f"N{index:02d}" for index in range(16))
        trainer.validate_final_fit_partition(
            all_groups, all_groups, (), True)
        with self.assertRaisesRegex(ValueError, "explicitly empty"):
            trainer.validate_final_fit_partition(
                all_groups, all_groups, ("N00",), True)

    def test_calibration_contains_repeat_and_pose_distance_boundaries(self) -> None:
        rows = v41.calibration_rows()
        self.assertEqual(len(rows), 10)
        self.assertEqual({row["role"] for row in rows}, {v41.CAL_ROLE})
        self.assertEqual({tuple(row["target_block_pos"]) for row in rows}, {tuple(v41.ANCHOR)})
        self.assertEqual(
            {(row["pose_variant"], row["distance_level"]) for row in rows[2:]},
            {(pose, distance) for pose in range(4) for distance in (0, 3)},
        )
        self.assertEqual(
            len({(row["camera_variant"], row["pose_variant"]) for row in rows[2:]}), 8)
        self.assertEqual(
            Counter(row["target_block_id"] for row in rows[2:]),
            Counter({block_id: 2 for block_id in v4.BLOCK_IDS}),
        )
        self.assertEqual(len({row["blueprint_sha256"] for row in rows}), 1)
        for field in (
            "target_block_id", "target_block_pos", "distance_level",
            "camera_variant", "pose_variant", "revisit_yaw_offset_deg",
            "revisit_pitch_offset_deg", "blueprint_sha256",
        ):
            self.assertEqual(rows[0][field], rows[1][field])

    def test_formal_counts_balance_and_fixed_anchor(self) -> None:
        rows = v41.formal_rows()
        train = [row for row in rows if row["role"] == v41.TRAIN_ROLE]
        blind = [row for row in rows if row["role"] == v41.BLIND_ROLE]
        self.assertEqual(len(train), 16)
        self.assertEqual(len(blind), 8)
        self.assertEqual({tuple(row["target_block_pos"]) for row in rows}, {tuple(v41.ANCHOR)})
        self.assertEqual({row["layout_variant"] for row in train}, set(range(4)))
        self.assertEqual({row["layout_variant"] for row in blind}, {4, 5})
        self.assertFalse(
            {row["blueprint_sha256"] for row in train}
            & {row["blueprint_sha256"] for row in blind})
        for fold in ("A", "B"):
            subset = [row for row in train if row["fold"] == fold]
            self.assertEqual(len(subset), 8)
            self.assertEqual(
                Counter(row["target_block_id"] for row in subset),
                Counter({block_id: 2 for block_id in v4.BLOCK_IDS}),
            )
            for factor in (
                    "arena_variant", "distance_level", "camera_variant", "pose_variant"):
                self.assertEqual(
                    Counter(row[factor] for row in subset),
                    Counter({value: 2 for value in range(4)}),
                )

    def test_formal_scene_contracts_are_unique_without_position_confound(self) -> None:
        rows = v41.formal_rows()
        for field in (
                "group_id", "scene_id", "scene_seed", "blueprint_sha256",
                "scene_contract_sha256"):
            self.assertEqual(len({row[field] for row in rows}), len(rows))

    def test_mask_range_derivation_is_deterministic_and_conservative(self) -> None:
        ranges = [[0.0679774306, 0.0679774306], [0.1073177083, 0.1073177083]]
        self.assertEqual(v41.derive_formal_mask_range(ranges), [0.06, 0.115])
        derived = v41.derive_formal_mask_range(ranges)
        self.assertLessEqual(derived[0], min(item[0] for item in ranges))
        self.assertGreaterEqual(derived[1], max(item[1] for item in ranges))
        with self.assertRaisesRegex(RuntimeError, "hard safety range"):
            v41.derive_formal_mask_range([[0.04, 0.05]])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            v41.derive_formal_mask_range([[0.06, math.nan]])

    def test_code_lock_extends_untouched_v4_lock(self) -> None:
        old = v41._ORIGINAL_CODE_LOCK()
        new = v41.code_lock()
        self.assertTrue(old.items() <= new.items())
        self.assertIn("run_minecraft_collection_v4_1.py", new)
        self.assertIn("test_minecraft_collection_v4_1_design.py", new)
        self.assertIn("verify_v41_frozen_training.py", new)
        self.assertIn("build_v41_training_collection_lock.py", new)
        self.assertIn("recover_v41_receipts.py", new)
        self.assertIn("eval_spatial_adapter_v41_latent.py", new)
        self.assertIn("eval_spatial_adapter_v41_rgb.py", new)
        self.assertIn("build_v41_canonical_warmstart.py", new)
        self.assertIn("verify_v41_frozen_model_inputs.py", new)
        self.assertIn("build_minecraft_spatial_adapter_v41_dataset.py", new)
        self.assertIn("prepare_minecraft_spatial_adapter_multiview_v41.py", new)
        self.assertIn("encode_minecraft_spatial_adapter_multiview_v41.py", new)
        self.assertIn("run_token_mixing_v41_twofold_workflow.py", new)
        self.assertIn("oasis_engine.py", new)
        self.assertIn("dit.py", new)
        self.assertIn("vae.py", new)

    def test_calibration_preregistration_rejects_mutation(self) -> None:
        outputs = v41.ROOT / "outputs"
        outputs.mkdir(parents=True, exist_ok=True)
        original_v41 = v41.CAL_OUTPUT
        with tempfile.TemporaryDirectory(prefix="v41_lock_test_", dir=outputs) as temporary:
            temporary_path = Path(temporary)
            v41.CAL_OUTPUT = temporary_path
            try:
                with v41.installed():
                    plan = v41.create_plan("calibration")
                    v41.verify_preregistration("calibration", plan)

                    mutation = copy.deepcopy(plan)
                    mutation["episodes"][0]["target_block_pos"] = [9, -59, 16]
                    with self.assertRaisesRegex(RuntimeError, "episode contract changed"):
                        v41.verify_preregistration("calibration", mutation)

                    protocol_mutation = copy.deepcopy(plan)
                    protocol_mutation["protocol"]["group_validation_policy"][
                        "rgb_drop_max_per_episode"] = 1
                    with self.assertRaisesRegex(RuntimeError, "protocol changed"):
                        v41.verify_preregistration("calibration", protocol_mutation)

                    input_mutation = copy.deepcopy(plan)
                    input_mutation["frozen_model_inputs"]["warmstart"]["sha256"] = "0" * 64
                    with self.assertRaisesRegex(RuntimeError, "frozen model inputs"):
                        v41.verify_preregistration("calibration", input_mutation)

                    # Coordinated edits to both mutable JSON files must still
                    # be rejected against the protocol regenerated from code.
                    prereg_path = temporary_path / "preregistration.json"
                    prereg = json.loads(prereg_path.read_text(encoding="utf-8"))
                    dual_input_plan = copy.deepcopy(plan)
                    dual_input_prereg = copy.deepcopy(prereg)
                    for value in (dual_input_plan, dual_input_prereg):
                        value["frozen_model_inputs"]["warmstart"]["sha256"] = "1" * 64
                    v4.core.write_json(prereg_path, dual_input_prereg)
                    with self.assertRaisesRegex(RuntimeError, "frozen model inputs"):
                        v41.verify_preregistration(
                            "calibration", dual_input_plan)
                    v4.core.write_json(prereg_path, prereg)

                    dual_plan = copy.deepcopy(plan)
                    dual_prereg = copy.deepcopy(prereg)
                    for value in (dual_plan, dual_prereg):
                        value["protocol"]["group_validation_policy"][
                            "rgb_drop_max_per_episode"] = 999
                    v4.core.write_json(prereg_path, dual_prereg)
                    with self.assertRaisesRegex(RuntimeError, "locked code"):
                        v41.verify_preregistration("calibration", dual_plan)
            finally:
                v41.CAL_OUTPUT = original_v41

    def test_import_does_not_patch_original_v4(self) -> None:
        self.assertEqual(len(v4.calibration_rows()), 4)
        self.assertEqual(
            {row["session_namespace"] for row in v4.formal_rows()
             if row["role"] == v4.TRAIN_ROLE}, {"v4_train"})

    def test_noncanonical_and_missing_session_paths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v41_path_test_", dir=v41.ROOT / "outputs") as tmp:
            relative = Path(tmp).relative_to(v41.ROOT)
            with self.assertRaisesRegex(RuntimeError, "not canonical"):
                v41._canonical_project_path(
                    f"{relative.as_posix()}/../{relative.name}", directory=True)
        with self.assertRaises((FileNotFoundError, RuntimeError)):
            v41._canonical_project_path(
                "outputs/definitely_missing_v41_session", directory=True)

    def test_session_tree_receipt_detects_file_mutation_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v41_tree_test_", dir=v41.ROOT / "outputs") as tmp:
            root = Path(tmp)
            data = root / "frame.bin"
            data.write_bytes(b"before")
            before = v41._session_file_manifest(root)
            data.write_bytes(b"after")
            after = v41._session_file_manifest(root)
            self.assertNotEqual(before["tree_sha256"], after["tree_sha256"])
            link = root / "alias.bin"
            link.symlink_to(data)
            with self.assertRaisesRegex(RuntimeError, "symbolic link"):
                v41._session_file_manifest(root)

    def test_training_selection_policy_is_shared_with_independent_verifier(self) -> None:
        self.assertEqual(v41.TRAINING_SELECTION_POLICY, frozen_verify.POLICY)

    def test_frozen_artifacts_must_be_distinct(self) -> None:
        all_code_paths = [
            *frozen_verify.EXPECTED_PREPROCESSING_CODE_PATHS.values(),
            *frozen_verify.EXPECTED_TRAINING_CODE_PATHS.values(),
        ]
        self.assertEqual(len(set(all_code_paths)), len(all_code_paths))
        self.assertNotEqual(
            frozen_verify.EXPECTED_TRAINING_CODE_PATHS["trainer"],
            frozen_verify.EXPECTED_TRAINING_CODE_PATHS["latent_evaluator"],
        )
        with tempfile.TemporaryDirectory(prefix="v41_artifact_test_", dir=v41.ROOT / "outputs") as tmp:
            path = Path(tmp) / "artifact.bin"
            path.write_bytes(b"artifact")
            record = {
                "path": str(path.relative_to(v41.ROOT)),
                "sha256": frozen_verify.file_sha256(path),
            }
            seen: set[Path] = set()
            frozen_verify.artifact(record, "first", seen)
            with self.assertRaisesRegex(RuntimeError, "share a file"):
                frozen_verify.artifact(record, "second", seen)

    def test_locked_view_selection_recomputes_tick_frame_camera_and_state(self) -> None:
        def input_state() -> dict:
            return {
                **{field: False for field in frozen_verify.ACTION_BOOLEAN_FIELDS},
                "hotbar_keys": [False] * 9,
                "derived_yaw_delta_deg": 0.0,
                "derived_pitch_delta_deg": 0.0,
            }

        def make_raw(scenario: str) -> dict:
            rgb, frames = [], []
            for index, tick in enumerate(range(0, 34, 3)):
                camera = [0.0, 0.0, 0.0] if index < 10 else [1.0, 0.0, 0.0]
                if index == 11:
                    camera = [2.0, 0.0, 0.0]
                rgb.append({
                    "index": index,
                    "latest_tick_index": tick,
                    "source_frame_index": index,
                    "path": f"rgb/rgb_{index:06d}.png",
                })
                frames.append({
                    "index": index,
                    "latest_tick_index": tick,
                    "camera": {
                        "position": camera,
                        "yaw_deg": float(camera[0]),
                        "pitch_deg": 0.0,
                        "vertical_fov_deg": 70.0,
                    },
                })
            ticks = []
            for tick in range(34):
                ticks.append({
                    "index": tick,
                    "input_state": input_state(),
                    "derived_action_25d": [0.0] * 25,
                    "tracked_voxel": {
                        "block_id": (
                            "minecraft:air"
                            if scenario == "break_revisit" and tick >= 3
                            else "minecraft:stone"
                        ),
                    },
                })
            return {"rgb": rgb, "frames": frames, "ticks": ticks}

        report = {
            "group": {"target_block_id": "minecraft:stone"},
            "phase_policy": {"destroy_tick": 3, "first_fully_out_tick": 30},
            "metrics": {"stable_revisit_ticks": [33]},
        }
        raw = {
            "break_revisit": make_raw("break_revisit"),
            "no_attack_revisit": make_raw("no_attack_revisit"),
        }
        selected = frozen_verify.locked_group_view_selection("N00", report, raw)
        self.assertEqual(set(selected), set(frozen_verify.EXPECTED_VIEW_IDS))
        self.assertEqual(
            selected["initial_clean"]["break_revisit"]["source_tick_index"], 27)
        self.assertEqual(
            selected["stable_revisit"]["break_revisit"]["source_tick_index"], 33)
        for view_id in frozen_verify.EXPECTED_VIEW_IDS:
            self.assertEqual(
                selected[view_id]["break_revisit"]["camera_signature"],
                selected[view_id]["no_attack_revisit"]["camera_signature"],
            )

        raw["no_attack_revisit"]["frames"][11]["camera"]["position"] = [3.0, 0.0, 0.0]
        with self.assertRaisesRegex(RuntimeError, "paired camera sequence"):
            frozen_verify.locked_group_view_selection("N00", report, raw)

        for mutation, message in (
                ([1.0] + [0.0] * 24, "selected view state/action"),
                ([0.0] * 24, "derived action shape"),
                ([math.nan] + [0.0] * 24, "invalid numeric evidence")):
            mutated = {
                "break_revisit": make_raw("break_revisit"),
                "no_attack_revisit": make_raw("no_attack_revisit"),
            }
            mutated["break_revisit"]["ticks"][27]["derived_action_25d"] = mutation
            with self.assertRaisesRegex(RuntimeError, message):
                frozen_verify.locked_group_view_selection("N00", report, mutated)

    def test_training_source_manifest_rejects_blind_contamination(self) -> None:
        folds = {
            "A": [f"N{i:02d}" for i in range(8)],
            "B": [f"N{i:02d}" for i in range(8, 16)],
        }
        collection = {"path": "outputs/lock.json", "sha256": "0" * 64,
                      "locked_root_sha256": "1" * 64}
        with tempfile.TemporaryDirectory(prefix="v41_source_test_", dir=v41.ROOT / "outputs") as tmp:
            path = Path(tmp) / "dataset.json"
            value = {
                "schema": "oasis_v41_dataset_source_manifest",
                "schema_version": 1,
                "training_collection_lock": collection,
                "partition": {
                    "training_role": "supplement_train",
                    "folds": folds,
                    "excluded_calibration_groups": [f"R{i:02d}" for i in range(10)],
                    "excluded_failed_v4_groups": ["T00"],
                    "excluded_blind_groups": ["Z00"],
                },
            }
            path.write_text(json.dumps(value), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "partition"):
                frozen_verify.validate_dataset_manifest(
                    path, {"path": str(path.relative_to(v41.ROOT)),
                           "sha256": frozen_verify.file_sha256(path)},
                    collection, {}, folds, [f"Z{i:02d}" for i in range(8)], {path})

    def test_independent_metric_recompute_rejects_old_46_mae_failure(self) -> None:
        groups = [f"N{i:02d}" for i in range(8)]
        latent_rows, rgb_rows = [], []
        for group_id in groups:
            for view_id in ("initial_clean", "stable_revisit"):
                pair_id = f"{group_id}_{view_id}"
                for state in ("intact", "destroyed"):
                    latent_rows.append({
                        "group_id": group_id, "pair_id": pair_id, "state": state,
                        "baseline_distance": 1.0,
                        "correct_distance": 0.8, "wrong_distance": 1.0,
                    })
                    rgb_rows.append({
                        "group_id": group_id, "pair_id": pair_id, "state": state,
                        "correct_mask_mae": 10.0 if state == "intact" else 46.0,
                        "wrong_mask_mae": 60.0, "inside_effect": 2.0,
                        "outside_effect": 1.0,
                        "zero_mask_rgb_bitwise_equal": True,
                        "zero_mask_latent_bitwise_equal": True,
                    })
        with tempfile.TemporaryDirectory(prefix="v41_metrics_test_", dir=v41.ROOT / "outputs") as tmp:
            latent_path = Path(tmp) / "latent.json"
            rgb_path = Path(tmp) / "rgb.json"
            latent_path.write_text(json.dumps({
                "schema": "oasis_v41_latent_fold_evidence",
                "schema_version": 1, "groups": groups,
                "loss_before": [1.0] * 32, "loss_after": [0.8] * 32,
                "comparisons": latent_rows}), encoding="utf-8")
            rgb_path.write_text(json.dumps({
                "schema": "oasis_v41_rgb_fold_evidence",
                "schema_version": 1, "evaluation_groups": groups,
                "comparisons": rgb_rows}), encoding="utf-8")
            result = frozen_verify.recompute_fold_metrics(
                "A_to_B", groups, latent_path, rgb_path)
            self.assertFalse(result["pass"])
            self.assertEqual(result["rgb"]["maximum_destroyed_mask_mae"], 46.0)
            inconsistent = json.loads(latent_path.read_text(encoding="utf-8"))
            inconsistent["loss_after"][0] = 0.0
            latent_path.write_text(json.dumps(inconsistent), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "differ from identity-bearing"):
                frozen_verify.recompute_fold_metrics(
                    "A_to_B", groups, latent_path, rgb_path)
            inconsistent["loss_after"][0] = 0.8
            latent_path.write_text(json.dumps(inconsistent), encoding="utf-8")
            wrong_schema = json.loads(latent_path.read_text(encoding="utf-8"))
            wrong_schema["schema"] = "WRONG"
            latent_path.write_text(json.dumps(wrong_schema), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "evidence identity"):
                frozen_verify.recompute_fold_metrics(
                    "A_to_B", groups, latent_path, rgb_path)
            wrong_schema["schema"] = "oasis_v41_latent_fold_evidence"
            latent_path.write_text(json.dumps(wrong_schema), encoding="utf-8")

            backend_path = Path(tmp) / "backend.py"
            backend_path.write_text("# frozen backend\n", encoding="utf-8")
            reference_groups = [f"N{i:02d}" for i in range(8, 16)]
            checkpoint_sha = "c" * 64
            backend_report_path = Path(tmp) / "backend_report.json"
            backend_pairs = []
            for group_id in groups:
                for view_id in ("initial_clean", "stable_revisit"):
                    backend_pairs.append({
                        "group_id": group_id,
                        "pair_id": f"{group_id}_{view_id}",
                        "view_id": view_id,
                        "intact_correct_mask_mae": 10.0,
                        "intact_swapped_mask_mae": 60.0,
                        "destroyed_correct_mask_mae": 46.0,
                        "destroyed_swapped_mask_mae": 60.0,
                        "state_effect_inside_mask_mae": 2.0,
                        "state_effect_outside_mask_mae": 1.0,
                    })
            backend_report_path.write_text(json.dumps({
                "schema": "oasis_v41_rgb_backend_report",
                "schema_version": 1,
                "status": "PASS",
                "checkpoint_sha256": checkpoint_sha,
                "source_manifest_sha256": "m" * 64,
                "source_latents_sha256": "l" * 64,
                "gate_scale": 1.0,
                "base_seed": 7120713,
                "ddim_steps": 10,
                "context_frames": 8,
                "window_mode": "exact",
                "sampler": "ddim",
                "screen_mode": True,
                "mean_mae_limit": 25.0,
                "max_destroyed_mae_limit": 45.0,
                "evaluation_groups": sorted(groups),
                "reference_groups": sorted(reference_groups),
                "neutrality": {
                    "pair_id": "N00_initial_clean",
                    "rgb_bitwise_equal": True,
                    "latent_bitwise_equal": True,
                },
                "pairs": backend_pairs,
            }), encoding="utf-8")
            latent = json.loads(latent_path.read_text(encoding="utf-8"))
            latent.update({
                "source_manifest_sha256": "m" * 64,
                "source_latents_sha256": "l" * 64,
                "baseline_checkpoint_sha256": "b" * 64,
                "checkpoint_sha256": checkpoint_sha,
                "seed": 20260716,
            })
            rgb = json.loads(rgb_path.read_text(encoding="utf-8"))
            rgb.update({
                "source_manifest_sha256": "m" * 64,
                "source_latents_sha256": "l" * 64,
                "checkpoint_sha256": checkpoint_sha,
                "reference_groups": reference_groups,
                "backend": {
                    "path": str(backend_path.relative_to(v41.ROOT)),
                    "sha256": frozen_verify.file_sha256(backend_path),
                    "report_path": str(backend_report_path.relative_to(v41.ROOT)),
                    "report_sha256": frozen_verify.file_sha256(backend_report_path),
                    "returncode": 0,
                },
            })
            latent_path.write_text(json.dumps(latent), encoding="utf-8")
            rgb_path.write_text(json.dumps(rgb), encoding="utf-8")
            lineage = {
                "source_manifest_sha256": "m" * 64,
                "source_latents_sha256": "l" * 64,
                "baseline_checkpoint_sha256": "b" * 64,
                "checkpoint_sha256": checkpoint_sha,
                "reference_groups": reference_groups,
                "seed": 20260716,
                "rgb_backend_path": str(backend_path.relative_to(v41.ROOT)),
                "rgb_backend_sha256": frozen_verify.file_sha256(backend_path),
            }
            frozen_verify.recompute_fold_metrics(
                "A_to_B", groups, latent_path, rgb_path,
                expected_lineage=lineage)
            tampered_rgb = json.loads(rgb_path.read_text(encoding="utf-8"))
            tampered_rgb["comparisons"][0]["correct_mask_mae"] = 9.0
            rgb_path.write_text(json.dumps(tampered_rgb), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "differ from backend"):
                frozen_verify.recompute_fold_metrics(
                    "A_to_B", groups, latent_path, rgb_path,
                    expected_lineage=lineage)
            rgb_path.write_text(json.dumps(rgb), encoding="utf-8")
            latent["checkpoint_sha256"] = "0" * 64
            latent_path.write_text(json.dumps(latent), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "lineage changed"):
                frozen_verify.recompute_fold_metrics(
                    "A_to_B", groups, latent_path, rgb_path,
                    expected_lineage=lineage)
            latent["checkpoint_sha256"] = checkpoint_sha
            latent_path.write_text(json.dumps(latent), encoding="utf-8")
            malformed = json.loads(latent_path.read_text(encoding="utf-8"))
            malformed["comparisons"][1]["state"] = "intact"
            latent_path.write_text(json.dumps(malformed), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "pair states"):
                frozen_verify.recompute_fold_metrics(
                    "A_to_B", groups, latent_path, rgb_path)

    def test_repeat_failure_is_persisted_and_blocks_resume(self) -> None:
        plan = {
            "phase": "calibration", "status": "IN_PROGRESS",
            "episodes": [],
            "groups": [
                {"group_id": "R00", "status": "PASS"},
                {"group_id": "R01", "status": "PASS"},
            ],
        }
        reports = {
            "R00": {"metrics": {"mask_fraction_mean": 0.08,
                                  "mask_bbox_range": [[1, 1, 2, 2]]}},
            "R01": {"metrics": {"mask_fraction_mean": 0.09,
                                  "mask_bbox_range": [[1, 1, 2, 2]]}},
        }
        original = v41.CAL_OUTPUT
        with tempfile.TemporaryDirectory(prefix="v41_repeat_test_", dir=v41.ROOT / "outputs") as tmp:
            v41.CAL_OUTPUT = Path(tmp)
            (Path(tmp) / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
            try:
                with mock.patch.object(
                        v41, "_validate_group_receipt",
                        side_effect=lambda _plan, group: ({}, reports[group["group_id"]])):
                    with self.assertRaisesRegex(RuntimeError, "not reproducible"):
                        v41._repeat_gate(plan)
                persisted = json.loads((Path(tmp) / "plan.json").read_text(encoding="utf-8"))
                self.assertEqual(persisted["status"], "FAIL")
                with self.assertRaisesRegex(RuntimeError, "recorded failure"):
                    v4.assert_no_recorded_failures(persisted)
            finally:
                v41.CAL_OUTPUT = original

    def test_receipt_recovery_promotes_exact_pending_states_only(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v41_receipt_state_", dir=v41.ROOT / "outputs") as tmp:
            root = Path(tmp)
            payload = {"schema_version": 1, "value": "exact"}

            def target(name: str) -> tuple[Path, dict]:
                path = root / "receipts" / f"{name}.json"
                return path, {
                    "id": name, "group_id": "R00",
                    "path": str(path.relative_to(v41.ROOT)),
                    "sha256": v41._json_file_sha256(payload),
                    "payload": payload,
                }

            pending_path, pending_target = target("pending")
            pending_path.parent.mkdir(parents=True)
            v4.core.write_json(
                pending_path.with_suffix(".json.pending"), payload)
            v41._ensure_recovered_receipt(pending_target)
            self.assertTrue(pending_path.is_file())
            self.assertFalse(pending_path.with_suffix(".json.pending").exists())

            temporary_path, temporary_target = target("temporary")
            v4.core.write_json(
                temporary_path.with_suffix(".json.pending.tmp"), payload)
            v41._ensure_recovered_receipt(temporary_target)
            self.assertTrue(temporary_path.is_file())

            malformed_path, malformed_target = target("malformed")
            malformed_path.with_suffix(".json.pending").write_text(
                "{not-json", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "malformed JSON"):
                v41._ensure_recovered_receipt(malformed_target)

            duplicate_path, duplicate_target = target("duplicate")
            v4.core.write_json(duplicate_path, payload)
            v4.core.write_json(duplicate_path.with_suffix(".json.pending"), payload)
            with self.assertRaisesRegex(RuntimeError, "multiple recovery receipt"):
                v41._ensure_recovered_receipt(duplicate_target)

    def test_recovery_plan_commit_is_single_snapshot_transition(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v41_plan_commit_", dir=v41.ROOT / "outputs") as tmp:
            path = Path(tmp) / "plan.json"
            before = {"status": "IN_PROGRESS", "value": 1}
            after = {"status": "IN_PROGRESS", "value": 2}
            v4.core.write_json(path, before)
            v4.core.write_json(path.with_suffix(".json.tmp"), after)
            v41._commit_plan_snapshot(path, before, after)
            self.assertEqual(json.loads(path.read_text()), after)
            self.assertFalse(path.with_suffix(".json.tmp").exists())

            v4.core.write_json(path, before)
            v4.core.write_json(path.with_suffix(".json.tmp"), {"value": 999})
            with self.assertRaisesRegex(RuntimeError, "differs from snapshots"):
                v41._commit_plan_snapshot(path, before, after)
            self.assertEqual(json.loads(path.read_text()), before)

    def test_recovery_ledger_is_ordered_chained_and_snapshot_bound(self) -> None:
        outputs = v41.ROOT / "outputs"
        original = v41.CAL_OUTPUT
        with tempfile.TemporaryDirectory(prefix="v41_ledger_", dir=outputs) as tmp:
            root = Path(tmp)
            v41.CAL_OUTPUT = root
            try:
                before = {
                    "phase": "calibration", "status": "IN_PROGRESS",
                    "episodes": [
                        {"episode_id": "E0", "group_id": "R00"},
                        {"episode_id": "E1", "group_id": "R01"},
                    ],
                    "groups": [],
                }

                def add_record(sequence: int, base: dict, episode_id: str,
                               previous: dict | None) -> tuple[dict, dict]:
                    receipt = root / "receipts/episodes" / f"{episode_id}.json"
                    payload = {
                        "schema_version": 1,
                        "episode_id": episode_id,
                        "session_manifest": {"tree_sha256": f"tree-{episode_id}"},
                    }
                    receipt.parent.mkdir(parents=True, exist_ok=True)
                    v4.core.write_json(receipt, payload)
                    target = {
                        "id": episode_id, "group_id": f"R0{sequence}",
                        "path": str(receipt.relative_to(v41.ROOT)),
                        "sha256": v41._json_file_sha256(payload),
                        "payload": payload,
                    }
                    targets = {"episodes": [target], "groups": []}
                    before_sha = v4.canonical_sha256(base)
                    transaction_id = v41._transaction_id(
                        sequence, previous, before_sha, targets)
                    after = v41._after_recovery_plan(
                        base, targets, sequence, transaction_id)
                    record = {
                        "schema_version": 2, "sequence": sequence,
                        "stage": "COMMIT_READY", "transaction_id": transaction_id,
                        "previous_record": previous, "before_plan": base,
                        "before_plan_sha256": before_sha, "targets": targets,
                        "target_root_sha256": v4.canonical_sha256(targets),
                        "after_plan": after,
                        "after_plan_sha256": v4.canonical_sha256(after),
                        "after_plan_file_sha256": v41._json_file_sha256(after),
                        "method": "test transaction",
                    }
                    path = v41._recovery_record_path(root, sequence)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    v4.core.write_json(path, record)
                    return after, {
                        "path": str(path.relative_to(v41.ROOT)),
                        "sha256": v41._sha256(path),
                    }

                after0, previous0 = add_record(0, before, "E0", None)
                after1, _ = add_record(1, after0, "E1", previous0)
                ledger = v41._audit_recovery_ledger(after1)
                self.assertEqual(len(ledger["records"]), 2)
                self.assertEqual(
                    ledger["records"][1]["target_group_ids"], ["R01"])
                tail_path = v41._recovery_record_path(root, 1)
                tail = json.loads(tail_path.read_text())
                original_tail = copy.deepcopy(tail)
                tail["targets"]["episodes"][0]["group_id"] = "Z99"
                tail["target_root_sha256"] = v4.canonical_sha256(tail["targets"])
                tail["transaction_id"] = v41._transaction_id(
                    1, tail["previous_record"], tail["before_plan_sha256"],
                    tail["targets"])
                tail["after_plan"]["recovery_history"][-1][
                    "transaction_id"] = tail["transaction_id"]
                tail["after_plan"]["provenance_audit"][
                    "transaction_id"] = tail["transaction_id"]
                tail["after_plan_sha256"] = v4.canonical_sha256(tail["after_plan"])
                tail["after_plan_file_sha256"] = v41._json_file_sha256(
                    tail["after_plan"])
                v4.core.write_json(tail_path, tail)
                with self.assertRaisesRegex(RuntimeError, "target identity"):
                    v41._audit_recovery_ledger(after1)
                v4.core.write_json(tail_path, original_tail)

                tail = copy.deepcopy(original_tail)
                tail["after_plan"]["coordinated_non_target_tamper"] = True
                tail["after_plan_sha256"] = v4.canonical_sha256(tail["after_plan"])
                tail["after_plan_file_sha256"] = v41._json_file_sha256(
                    tail["after_plan"])
                v4.core.write_json(tail_path, tail)
                with self.assertRaisesRegex(RuntimeError, "deterministic transition"):
                    v41._audit_recovery_ledger(after1)
                v4.core.write_json(tail_path, original_tail)
                v41._recovery_record_path(root, 0).unlink()
                with self.assertRaisesRegex(RuntimeError, "sequence gap"):
                    v41._audit_recovery_ledger(after1)
            finally:
                v41.CAL_OUTPUT = original

    def test_pending_transaction_upgrade_and_audit_failure_are_fail_closed(self) -> None:
        outputs = v41.ROOT / "outputs"
        original = v41.CAL_OUTPUT
        with tempfile.TemporaryDirectory(prefix="v41_transaction_", dir=outputs) as tmp:
            root = Path(tmp)
            v41.CAL_OUTPUT = root
            try:
                before = {
                    "phase": "calibration", "status": "IN_PROGRESS",
                    "episodes": [{
                        "episode_id": "E0", "group_id": "R00", "status": "PASS"}],
                    "groups": [{"group_id": "R00", "status": "RUNNING"}],
                }
                v4.core.write_json(root / "plan.json", before)
                payload = {
                    "schema_version": 1,
                    "episode_id": "E0",
                    "session_manifest": {"tree_sha256": "tree"},
                }
                receipt = root / "receipts/episodes/E0.json"
                target = {
                    "id": "E0", "group_id": "R00",
                    "path": str(receipt.relative_to(v41.ROOT)),
                    "sha256": v41._json_file_sha256(payload), "payload": payload,
                }
                targets = {"episodes": [target], "groups": []}
                transaction_id = v41._transaction_id(
                    0, None, v4.canonical_sha256(before), targets)
                intent = {
                    "schema_version": 2, "sequence": 0, "stage": "INTENT",
                    "transaction_id": transaction_id, "previous_record": None,
                    "before_plan": before,
                    "before_plan_sha256": v4.canonical_sha256(before),
                    "targets": targets,
                    "target_root_sha256": v4.canonical_sha256(targets),
                    "method": "test",
                }
                pending = v41._recovery_pending_path(root, 0)
                pending.parent.mkdir(parents=True)
                v4.core.write_json(pending, intent)
                ready = {
                    **intent, "stage": "COMMIT_READY", "after_plan": before,
                    "after_plan_sha256": v4.canonical_sha256(before),
                    "after_plan_file_sha256": v41._json_file_sha256(before),
                }
                v4.core.write_json(
                    pending.with_suffix(pending.suffix + ".tmp"), ready)
                loaded_path, loaded = v41._load_pending_recovery(root, 0)
                self.assertEqual(loaded_path, pending)
                self.assertEqual(loaded["stage"], "COMMIT_READY")

                pending.unlink()
                with mock.patch.object(
                        v41, "_audit_existing_receipt_references"), mock.patch.object(
                        v41, "_discover_recovery_targets", return_value=(["E0"], [])), mock.patch.object(
                        v41, "_expected_recovery_targets", return_value=targets), mock.patch.object(
                        v41, "_ensure_recovered_receipt"), mock.patch.object(
                        v41, "audit_collected_groups", side_effect=RuntimeError("audit boom")):
                    plan = copy.deepcopy(before)
                    with self.assertRaisesRegex(RuntimeError, "audit boom"):
                        v41.recover_receipts(plan)
                persisted = json.loads((root / "plan.json").read_text())
                self.assertEqual(persisted["status"], "FAIL")
                self.assertEqual(persisted["provenance_audit"]["status"], "FAIL")
            finally:
                v41.CAL_OUTPUT = original


if __name__ == "__main__":
    unittest.main()
