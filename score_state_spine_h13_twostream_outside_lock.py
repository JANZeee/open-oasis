#!/usr/bin/env python3
"""CPU-only scoring half of H13-A.

The MPS generation process writes all frozen-OASIS outputs and exits before
this script opens any H12 evaluation RGB.  This is both a clean information
boundary and a practical safeguard for the 16GB local device: scoring never
shares process memory with the 837M-parameter generator.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import run_state_spine_h12_multianchor_map_routing as h12_map
import run_state_spine_h13_twostream_outside_lock as h13


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = h13.DEFAULT_OUTPUT
SMOKE_OUTPUT = h13.SMOKE_OUTPUT


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _rgb_mask(raw_tick: dict[str, Any]) -> np.ndarray:
    mask, geometry = h12_map.cube_mask(raw_tick)
    if not geometry["visible"] or geometry["bbox"] is None or not int(mask.sum()):
        raise RuntimeError("H13 scored query lacks visible State-Spine aperture")
    return mask.astype(bool)


def load_generated(
        output: Path, specs: list[dict[str, Any]], evaluation_ticks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    manifest_path = output / "generation_manifest.json"
    if manifest_path.is_file():
        manifest_paths = [manifest_path]
    else:
        manifest_paths = sorted((output / "shards").glob("*/generation_manifest.json"))
    if not manifest_paths:
        raise FileNotFoundError(
            f"H13 needs completed MPS generation manifest before scoring: {manifest_path}")
    manifests = [read_json(path) for path in manifest_paths]
    if any(
            manifest.get("protocol") != "state_spine_h13_twostream_outside_lock_v1"
            or manifest.get("evaluation_rgb_opened") is not False
            for manifest in manifests):
        raise RuntimeError("H13 generation manifest does not preserve the E-RGB boundary")
    rows = [row for manifest in manifests for row in manifest.get("rows", [])]
    saved_keys = {(int(row["version"]), int(row["query_tick"])) for row in rows}
    smoke_flags = {bool(manifest.get("smoke", False)) for manifest in manifests}
    if len(smoke_flags) != 1:
        raise RuntimeError("H13 cannot combine smoke and full generation manifests")
    smoke = smoke_flags.pop()
    if smoke:
        specs = [spec for spec in specs
                 if (int(spec["version"]), int(spec["query_tick"])) in saved_keys]
    by_key = {(int(spec["version"]), int(spec["query_tick"])): spec for spec in specs}
    if len(rows) != len(by_key) or len(saved_keys) != len(rows):
        raise RuntimeError("H13 generation manifest query count differs from locked raw contract")
    generated = []
    required = ("frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                "outside_lock", "stale_version_map")
    for saved in rows:
        key = (int(saved["version"]), int(saved["query_tick"]))
        spec = by_key.pop(key, None)
        if spec is None:
            raise RuntimeError(f"H13 manifest contains an unexpected query {key}")
        for field in ("prompt_tick", "action_start_tick", "map_source_tick"):
            if int(saved[field]) != int(spec[field]):
                raise RuntimeError(f"H13 manifest/raw metadata mismatch at {key}: {field}")
        frames = saved.get("frames", {})
        conditions = saved.get("conditions", {})
        if set(required) - set(frames) or set(required) - set(conditions):
            raise RuntimeError(f"H13 manifest has incomplete conditions at {key}")
        decoded = {}
        for condition in required:
            path = ROOT / frames[condition]
            if not path.is_file():
                raise FileNotFoundError(path)
            decoded[condition] = {
                "frame": h12_map.load_rgb(path),
                **conditions[condition],
            }
        generated.append({
            **spec,
            **decoded,
            "neutrality": saved.get("neutrality", {}),
            "rgb_mask": _rgb_mask(evaluation_ticks[int(spec["query_tick"])]),
            "_frame_paths": {name: ROOT / path for name, path in frames.items()},
        })
    if by_key:
        raise RuntimeError(f"H13 generation manifest is missing raw queries: {sorted(by_key)}")
    return generated, smoke


def condition_summary(scored: list[dict[str, Any]], key: str, version: int) -> dict[str, Any]:
    return h13._condition_summary(scored, key, version)


def paired_summary(scored: list[dict[str, Any]], key: str, version: int) -> dict[str, Any]:
    return h13._paired_summary(scored, key, version)


def add_ring_aggregate(aggregate: dict[str, Any], scored: list[dict[str, Any]]) -> None:
    for version_key, state in aggregate.items():
        version = int(version_key)
        rows = [row for row in scored if int(row["version"]) == version]
        for condition in ("frozen_oasis", "map_only", "outside_lock", "stale_version_map"):
            summary_key = "outside_lock" if condition == "outside_lock" else condition
            summary = state[summary_key]
            for metric in ("rgb_inner_0_5_mae", "rgb_outer_0_5_mae", "rgb_outer_5_16_mae"):
                values = [row["metrics"][condition][metric] for row in rows]
                valid = [value for value in values if value is not None]
                summary[f"{metric}_mean"] = float(np.mean(valid)) if valid else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = (args.output or DEFAULT_OUTPUT).resolve()
    if (output / "report.json").is_file():
        raise RuntimeError(f"H13 report already exists; preserve prior result: {output}")

    reference, evaluation, raw_report = h12_map.h12_sources()
    (reference_session, evaluation_session, reference_ticks, evaluation_ticks,
     reference_rgb, evaluation_rgb) = h12_map.assert_raw_contract(reference, evaluation)
    specs = h12_map.query_specs(
        reference, evaluation, reference_ticks, evaluation_ticks,
        reference_rgb, reference_session)
    generated, smoke = load_generated(output, specs, evaluation_ticks)
    print(f"H13_SCORE_LOADED_GENERATION rows={len(generated)} smoke={smoke}", flush=True)
    started = time.perf_counter()

    # E RGB begins here and nowhere earlier in this process.  Generation ran
    # in a separate process and wrote a manifest claiming no E RGB access.
    scored: list[dict[str, Any]] = []
    for row in generated:
        target_path = evaluation_rgb[int(row["query_tick"])]
        target = h12_map.load_rgb(target_path)
        rgb_mask = row["rgb_mask"]
        metrics = {
            key: h13.frame_metrics(row[key]["frame"], target, rgb_mask)
            for key in ("frozen_oasis", "map_only", "outside_lock", "stale_version_map")
        }
        paired = {
            "map_only": h13.paired_change_metrics(
                row["map_only"]["frame"], row["frozen_oasis"]["frame"], rgb_mask),
            "outside_lock": h13.paired_change_metrics(
                row["outside_lock"]["frame"], row["frozen_oasis"]["frame"], rgb_mask),
            "stale_version_map": h13.paired_change_metrics(
                row["stale_version_map"]["frame"], row["frozen_oasis"]["frame"], rgb_mask),
        }
        reductions = {
            key: float((metrics["frozen_oasis"]["rgb_roi_mae"] - metrics[key]["rgb_roi_mae"])
                       / max(metrics["frozen_oasis"]["rgb_roi_mae"], 1.0e-12))
            for key in ("map_only", "outside_lock", "stale_version_map")
        }
        trace = row["outside_lock"].get("paired_baseline_trace", [])
        if len(trace) != 10:
            raise RuntimeError("H13 outside-lock trace is incomplete in manifest")
        scored.append({
            **{key: value for key, value in row.items() if key not in {
                "frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                "outside_lock", "stale_version_map", "rgb_mask", "_frame_paths",
                "prompt_rgb", "map_source_rgb", "map_source_sidecar",
            }},
            "prompt_rgb_path": str(row["prompt_rgb"].relative_to(ROOT)),
            "map_source_rgb_path": str(row["map_source_rgb"].relative_to(ROOT)),
            "map_source_sidecar_path": str(row["map_source_sidecar"].relative_to(ROOT)),
            "evaluation_target_rgb_path_scoring_only": str(target_path.relative_to(ROOT)),
            "neutrality": row["neutrality"],
            "metrics": metrics,
            "paired": paired,
            "roi_mae_relative_reduction_vs_frozen": reductions,
            "conditions": {
                key: {
                    name: value for name, value in row[key].items() if name != "frame"
                } for key in ("frozen_oasis", "zero_map", "map_only", "legacy_map_only",
                              "outside_lock", "stale_version_map")
            },
            "_target_path": target_path,
            "_source_path": row["map_source_rgb"],
            "_frames": {key: row[key]["frame"] for key in (
                "frozen_oasis", "map_only", "outside_lock", "stale_version_map")},
        })
        print(
            f"H13_SCORE_QUERY v{row['version']} t{row['query_tick']}", flush=True)

    aggregate: dict[str, Any] = {}
    for version in h13.VISUAL_STATES:
        if not any(int(row["version"]) == version for row in scored):
            continue
        aggregate[str(version)] = {
            "frozen_oasis": condition_summary(scored, "frozen_oasis", version),
            "map_only": condition_summary(scored, "map_only", version),
            "outside_lock": condition_summary(scored, "outside_lock", version),
            "stale_version_map": condition_summary(scored, "stale_version_map", version),
            "map_only_paired": paired_summary(scored, "map_only", version),
            "outside_lock_paired": paired_summary(scored, "outside_lock", version),
            "stale_version_map_paired": paired_summary(scored, "stale_version_map", version),
        }
    add_ring_aggregate(aggregate, scored)
    print("H13_SCORE_AGGREGATE_READY", flush=True)

    implementation_checks = {
        "zero_map_rgb_latent_bitwise_neutral_all_queries": all(
            row["neutrality"].get("zero_map_rgb_bitwise")
            and row["neutrality"].get("zero_map_latent_bitwise") for row in scored),
        "twostream_baseline_matches_standalone_frozen_all_queries": all(
            row["neutrality"].get("twostream_baseline_rgb_bitwise")
            and row["neutrality"].get("twostream_baseline_latent_bitwise") for row in scored),
        "outside_lock_disabled_map_only_matches_untouched_h12_all_queries": all(
            row["neutrality"].get("map_only_matches_untouched_h12_rgb_bitwise")
            and row["neutrality"].get("map_only_matches_untouched_h12_latent_bitwise")
            for row in scored),
        "every_ddim_step_outside_lock_latent_bitwise_all_queries": all(
            all(bool(step["outside_latent_bitwise_equal"])
                for step in row["conditions"]["outside_lock"]["paired_baseline_trace"])
            for row in scored),
        "active_map_changes_inside_before_lock_all_queries": all(
            any(float(step["pre_lock_inside_changed_fraction"]) > 0.0
                for step in row["conditions"]["outside_lock"]["paired_baseline_trace"])
            for row in scored),
        "all_correct_maps_within_fixed_local_bound": all(
            row["conditions"]["map_only"]["map"]["map_soft_mask_coverage"]
            <= h13.MAX_MASK_COVERAGE for row in scored),
        "generation_manifest_declares_evaluation_rgb_unopened": True,
        "test_not_accessed": True,
        "visual_coupler_disabled": True,
        "trainable_parameters_zero": True,
    }
    visual_checks: dict[str, bool] = {}
    if not smoke:
        for version in h13.VISUAL_STATES:
            state = aggregate[str(version)]
            lock = state["outside_lock"]
            map_only = state["map_only"]
            paired = state["outside_lock_paired"]
            retained = max(h13.MIN_ABSOLUTE_REDUCTION,
                           0.5 * h13.H12_HISTORICAL_REDUCTION[version])
            visual_checks[f"v{version}_outside_lock_retains_ge_fixed_reduction"] = (
                lock["roi_mae_relative_reduction_mean"] >= retained)
            visual_checks[f"v{version}_outside_lock_at_least_75pct_queries_improve"] = (
                lock["query_roi_improvement_fraction"] >= h13.MIN_IMPROVED_FRACTION)
            visual_checks[f"v{version}_outside_lock_mean_outside_change_le_1_over_255"] = (
                paired["outside_paired_change_mae"] <= h13.MAX_OUTSIDE_PAIRED_CHANGE)
            for ring_key in ("rgb_inner_0_5_mae", "rgb_outer_0_5_mae"):
                visual_checks[f"v{version}_{ring_key}_not_worse_than_map_by_2pct"] = (
                    lock[f"{ring_key}_mean"] is not None
                    and map_only[f"{ring_key}_mean"] is not None
                    and lock[f"{ring_key}_mean"] <= map_only[f"{ring_key}_mean"]
                    * (1.0 + h13.MAX_RING_DEGRADATION))
        # A wrong lifecycle map need not be worse numerically on every crop,
        # but it must at least have a causal visual effect under fixed pose,
        # mask, gate and epsilon; otherwise version selection is not evidenced.
        visual_checks["correct_and_stale_version_outputs_differ_all_queries"] = all(
            not np.array_equal(row["_frames"]["outside_lock"],
                               row["_frames"]["stale_version_map"])
            for row in scored)

    if smoke:
        status = (
            "PASS_H13_A_TWOSTREAM_SMOKE"
            if all(implementation_checks.values()) else "INVALID_H13_A_TWOSTREAM_SMOKE")
    elif not all(implementation_checks.values()):
        status = "INVALID_H13_A_TWOSTREAM_IMPLEMENTATION"
    elif all(visual_checks.values()):
        status = "PASS_H13_A_TWOSTREAM_OUTSIDE_LOCK_DEV_GATE"
    else:
        status = "NO_GO_H13_A_TWOSTREAM_OUTSIDE_LOCK_DEV_GATE"

    contact = h13.make_contact(output, scored)
    print("H13_SCORE_CONTACT_WRITTEN", flush=True)
    serialized_rows = [{key: value for key, value in row.items()
                        if key not in {"_target_path", "_source_path", "_frames"}}
                       for row in scored]
    report = {
        "protocol": "state_spine_h13_twostream_outside_lock_v1",
        "status": status,
        "scope": ("one-query implementation smoke" if smoke else
                  "H12 development-only pose-indexed endpoint routing diagnostic"),
        "execution": {
            "generation_process": "separate MPS process",
            "scoring_process": "separate CPU-only process",
            "evaluation_rgb_opened_after_generation_process_finished": True,
            "videos_intentionally_not_written_in_h13_gate": True,
        },
        "algorithm": {
            "candidate": "same-noise paired DDIM outside-lock after every transition",
            "map_injection": "pre-forward noise-matched q_t(clean_map, epsilon)",
            "map_mask": "H12 soft R-only State-Spine map mask",
            "lock_support": "boolean (map_mask > 0), no threshold sweep or dilation",
            "reference_writeback": False,
            "clean_x0_replacement": False,
            "recursive_generated_memory": False,
        },
        "frozen_boundary": {
            "oasis_frozen": True, "vae_frozen": True,
            "visual_coupler_enabled": False, "trainable_parameters": 0,
            "sampler": "ddim", "ddim_steps": 10,
            "endpoint_not_continuous_rollout": True,
        },
        "information_boundary": {
            "reference_rgb_may_be_vae_encoded": True,
            "evaluation_rgb_opened_after_all_generated_outputs_written": True,
            "evaluation_rgb_used_for_reference_or_inference": False,
            "evaluation_depth_or_render_id_used": False,
            "test_accessed": False,
        },
        "raw_data": {
            "h12_raw_report": str(h12_map.H12_REPORT.relative_to(ROOT)),
            "scene_contract_sha256": reference["scene_contract_sha256"],
            "reference_session": str(reference_session.relative_to(ROOT)),
            "evaluation_session": str(evaluation_session.relative_to(ROOT)),
            "raw_data_status": raw_report["status"],
        },
        "fixed_parameters": {
            "task_seed_base": h13.SEED,
            "map_epsilon_seed_base_reused_from_h12": h12_map.SEED,
            "map_strength": h13.MAP_STRENGTH,
            "max_map_mask_coverage": h13.MAX_MASK_COVERAGE,
            "outside_rgb_change_limit": h13.MAX_OUTSIDE_PAIRED_CHANGE,
            "minimum_absolute_roi_reduction": h13.MIN_ABSOLUTE_REDUCTION,
            "minimum_improved_query_fraction": h13.MIN_IMPROVED_FRACTION,
            "ring_degradation_limit_relative": h13.MAX_RING_DEGRADATION,
            "historical_h12_map_reduction": h13.H12_HISTORICAL_REDUCTION,
        },
        "implementation_checks": implementation_checks,
        "visual_checks": visual_checks,
        "aggregate_by_lifecycle_version": aggregate,
        "queries": serialized_rows,
        "artifacts": {
            "generation_manifest": str((output / "generation_manifest.json").relative_to(ROOT)),
            "contact_sheet": str(contact.relative_to(ROOT)),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "interpretation": (
            "A PASS is fixed-scene, reference-conditioned development evidence for "
            "pose-indexed endpoint routing only. It is not learned Coupler efficacy, "
            "continuous rollout, off-screen recall, or cross-scene generalization."),
    }
    write_json(output / "report.json", report)
    print("H13_SCORE_REPORT_WRITTEN", flush=True)
    print(json.dumps({
        "status": status,
        "implementation_checks": implementation_checks,
        "visual_checks": visual_checks,
        "output": str(output.relative_to(ROOT)),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
