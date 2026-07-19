"""Static tests for the preregistered Minecraft V4 collection design."""
from __future__ import annotations

import copy
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import run_minecraft_collection_v4 as v4


class MinecraftCollectionV4DesignTest(unittest.TestCase):
    def test_calibration_is_excluded_and_covers_all_distances(self) -> None:
        rows = v4.calibration_rows()
        self.assertEqual(len(rows), 4)
        self.assertEqual({row["role"] for row in rows}, {v4.CAL_ROLE})
        self.assertEqual({row["distance_level"] for row in rows}, set(range(4)))
        self.assertEqual({row["arena_variant"] for row in rows}, {0})
        self.assertEqual({row["layout_variant"] for row in rows}, {0})
        self.assertEqual({row["camera_variant"] for row in rows}, {0})
        self.assertEqual({row["pose_variant"] for row in rows}, {2})
        self.assertEqual({row["scene_seed"] % 2 for row in rows}, {0})
        self.assertEqual(len({tuple(row["target_block_pos"]) for row in rows}), 1)
        self.assertEqual(len({row["blueprint_sha256"] for row in rows}), 1)
        self.assertEqual(
            {row["session_namespace"] for row in rows}, {"v4_calibration"})

    def test_formal_counts_and_physical_namespaces(self) -> None:
        rows = v4.formal_rows()
        self.assertEqual(Counter(row["role"] for row in rows), Counter({
            v4.TRAIN_ROLE: 16,
            v4.BLIND_ROLE: 8,
        }))
        self.assertEqual(
            {row["session_namespace"] for row in rows if row["role"] == v4.TRAIN_ROLE},
            {"v4_train"},
        )
        self.assertEqual(
            {row["session_namespace"] for row in rows if row["role"] == v4.BLIND_ROLE},
            {"v4_sealed_blind"},
        )

    def test_each_training_fold_is_factor_balanced(self) -> None:
        train = [row for row in v4.formal_rows() if row["role"] == v4.TRAIN_ROLE]
        for fold in ("A", "B"):
            rows = [row for row in train if row["fold"] == fold]
            self.assertEqual(
                Counter(row["target_block_id"] for row in rows),
                Counter({block_id: 2 for block_id in v4.BLOCK_IDS}),
            )
            for factor in (
                    "arena_variant", "distance_level", "camera_variant", "pose_variant"):
                self.assertEqual(
                    Counter(row[factor] for row in rows),
                    Counter({value: 2 for value in range(4)}),
                )

    def test_each_material_sees_every_training_factor_level(self) -> None:
        train = [row for row in v4.formal_rows() if row["role"] == v4.TRAIN_ROLE]
        for block_id in v4.BLOCK_IDS:
            rows = [row for row in train if row["target_block_id"] == block_id]
            for factor in (
                    "arena_variant", "distance_level", "camera_variant", "pose_variant"):
                self.assertEqual({row[factor] for row in rows}, set(range(4)))

    def test_pairwise_coverage_has_no_complete_factor_confound(self) -> None:
        train = [row for row in v4.formal_rows() if row["role"] == v4.TRAIN_ROLE]
        diagnostics = v4.pairwise_factor_diagnostics(train)
        self.assertEqual(diagnostics["total_covered_cells_of_96"], 70)
        self.assertEqual(diagnostics["total_squared_deviation"], 56)
        for item in diagnostics["pairs"].values():
            self.assertGreaterEqual(item["covered_cells_of_16"], 9)
            self.assertLessEqual(item["max_cell_count"], 3)

    def test_blind_scene_contract_is_disjoint(self) -> None:
        rows = v4.formal_rows()
        train = [row for row in rows if row["role"] == v4.TRAIN_ROLE]
        blind = [row for row in rows if row["role"] == v4.BLIND_ROLE]
        self.assertEqual({row["layout_variant"] for row in train}, set(range(4)))
        self.assertEqual({row["layout_variant"] for row in blind}, {4, 5})
        for field in (
                "scene_id", "scene_seed", "target_block_pos", "blueprint_sha256",
                "scene_contract_sha256"):
            train_values = {
                tuple(row[field]) if isinstance(row[field], list) else row[field]
                for row in train}
            blind_values = {
                tuple(row[field]) if isinstance(row[field], list) else row[field]
                for row in blind}
            self.assertFalse(train_values & blind_values)

    def test_design_digest_is_deterministic(self) -> None:
        first = v4.canonical_sha256(v4.immutable_groups(v4.formal_rows()))
        second = v4.canonical_sha256(v4.immutable_groups(v4.formal_rows()))
        self.assertEqual(first, second)
        self.assertRegex(first, r"^[0-9a-f]{64}$")

    def test_preregistration_rejects_protocol_and_episode_mutation(self) -> None:
        outputs = v4.ROOT / "outputs"
        outputs.mkdir(parents=True, exist_ok=True)
        original = v4.CAL_OUTPUT
        with tempfile.TemporaryDirectory(prefix="v4_lock_test_", dir=outputs) as temporary:
            v4.CAL_OUTPUT = Path(temporary)
            try:
                plan = v4.create_plan("calibration")
                v4.verify_preregistration("calibration", plan)

                protocol_mutation = copy.deepcopy(plan)
                protocol_mutation["protocol"]["group_validation_policy"][
                    "rgb_drop_max_per_episode"] = 99
                with self.assertRaisesRegex(RuntimeError, "protocol changed"):
                    v4.verify_preregistration("calibration", protocol_mutation)

                episode_mutation = copy.deepcopy(plan)
                episode_mutation["episodes"][0]["session_namespace"] = "v4_train"
                with self.assertRaisesRegex(RuntimeError, "episode contract changed"):
                    v4.verify_preregistration("calibration", episode_mutation)

                warmup_mutation = copy.deepcopy(plan)
                warmup_mutation["episodes"][0]["warmup_ticks"] = 999
                with self.assertRaisesRegex(RuntimeError, "episode contract changed"):
                    v4.verify_preregistration("calibration", warmup_mutation)
            finally:
                v4.CAL_OUTPUT = original


if __name__ == "__main__":
    unittest.main()
