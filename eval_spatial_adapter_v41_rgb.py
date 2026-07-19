"""Run the frozen RGB backend and emit V4.1 per-state fold evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/bin/python"
BACKEND = ROOT / "eval_token_mixing_v4_2_formal_rgb.py"
DATASET_ROOT = ROOT / "outputs/minecraft_collection_v4_1/training/dataset"
VIEW_IDS = ("initial_clean", "stable_revisit")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def groups(value: str, label: str) -> tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(",") if item.strip())
    if len(result) != 8 or len(set(result)) != 8 or any(
            not item.startswith("N") for item in result):
        raise RuntimeError(f"{label} must contain eight unique N-groups")
    return result


def project_backend_comparisons(report: dict, evaluation: tuple[str, ...]) -> list[dict]:
    """Deterministically project the independent backend's raw pair metrics."""
    expected_pair_ids = {
        f"{group_id}_{view_id}"
        for group_id in evaluation for view_id in VIEW_IDS}
    pairs = report.get("pairs")
    neutrality = report.get("neutrality")
    if (not isinstance(pairs, list) or len(pairs) != len(expected_pair_ids)
            or {row.get("pair_id") for row in pairs} != expected_pair_ids
            or not isinstance(neutrality, dict)
            or neutrality.get("pair_id") not in expected_pair_ids
            or type(neutrality.get("rgb_bitwise_equal")) is not bool
            or type(neutrality.get("latent_bitwise_equal")) is not bool):
        raise RuntimeError("frozen RGB backend pair/neutrality evidence changed")
    required_values = (
        "intact_correct_mask_mae", "intact_swapped_mask_mae",
        "destroyed_correct_mask_mae", "destroyed_swapped_mask_mae",
        "state_effect_inside_mask_mae", "state_effect_outside_mask_mae",
    )
    comparisons = []
    for row in sorted(pairs, key=lambda item: item.get("pair_id", "")):
        pair_id = row.get("pair_id")
        group_id = row.get("group_id")
        view_id = row.get("view_id")
        if (group_id not in evaluation or view_id not in VIEW_IDS
                or pair_id != f"{group_id}_{view_id}"):
            raise RuntimeError(f"frozen RGB backend pair identity changed: {pair_id}")
        values = {key: row.get(key) for key in required_values}
        if any(type(value) not in (int, float) or isinstance(value, bool)
               or not math.isfinite(float(value)) or not 0.0 <= float(value) <= 255.0
               for value in values.values()):
            raise RuntimeError(f"frozen RGB backend metric changed: {pair_id}")
        shared = {
            "group_id": group_id,
            "pair_id": pair_id,
            "inside_effect": values["state_effect_inside_mask_mae"],
            "outside_effect": values["state_effect_outside_mask_mae"],
            "zero_mask_rgb_bitwise_equal": neutrality["rgb_bitwise_equal"],
            "zero_mask_latent_bitwise_equal": neutrality["latent_bitwise_equal"],
        }
        comparisons.extend((
            {
                **shared, "state": "intact",
                "correct_mask_mae": values["intact_correct_mask_mae"],
                "wrong_mask_mae": values["intact_swapped_mask_mae"],
            },
            {
                **shared, "state": "destroyed",
                "correct_mask_mae": values["destroyed_correct_mask_mae"],
                "wrong_mask_mae": values["destroyed_swapped_mask_mae"],
            },
        ))
    return comparisons


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--evaluation-groups", required=True)
    parser.add_argument("--reference-groups", required=True)
    parser.add_argument("--backend-output", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = args.source.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    evaluation = groups(args.evaluation_groups, "evaluation groups")
    reference = groups(args.reference_groups, "reference groups")
    if (source != DATASET_ROOT.resolve() or set(evaluation) & set(reference)
            or set(evaluation) | set(reference)
            != {f"N{index:02d}" for index in range(16)}):
        raise RuntimeError("RGB reference and evaluation folds overlap")
    backend_output = args.backend_output.resolve()
    if ((backend_output.exists()
         and (not backend_output.is_dir() or any(backend_output.iterdir())))
            or args.output.exists()):
        raise RuntimeError("RGB evidence output must be new and empty")
    backend_output.mkdir(parents=True, exist_ok=True)
    manifest_path = source / "multiview_manifest.jsonl"
    latents_path = source / "multiview_latents.pt"
    source_manifest_sha256 = sha256(manifest_path)
    source_latents_sha256 = sha256(latents_path)
    environment = os.environ.copy()
    environment.update({
        "SPATIAL_ADAPTER_RGB_SOURCE": str(source.relative_to(ROOT)),
        "SPATIAL_ADAPTER_RGB_CHECKPOINT": str(checkpoint.relative_to(ROOT)),
        "SPATIAL_ADAPTER_RGB_OUTPUT": str(backend_output.relative_to(ROOT)),
        "SPATIAL_ADAPTER_RGB_GROUPS": ",".join(evaluation),
        "SPATIAL_ADAPTER_RGB_REFERENCE_GROUPS": ",".join(reference),
        "SPATIAL_ADAPTER_RGB_SCREEN_MODE": "1",
        "SPATIAL_ADAPTER_RGB_GATE_SCALE": "1.0",
        "SPATIAL_ADAPTER_RGB_MEAN_MAE_LIMIT": "25.0",
        "SPATIAL_ADAPTER_RGB_MAX_DESTROYED_MAE_LIMIT": "45.0",
    })
    result = subprocess.run(
        [str(PYTHON), str(BACKEND)], cwd=ROOT, env=environment,
        text=True, capture_output=True, check=False)
    report_path = backend_output / "report.json"
    if result.returncode not in (0, 2) or not report_path.is_file():
        raise RuntimeError(
            "frozen RGB backend failed without auditable evidence: "
            + (result.stdout + result.stderr)[-4000:])
    report = json.loads(report_path.read_text(encoding="utf-8"))
    expected_returncode = 0 if report.get("status") == "PASS" else 2
    if (report.get("schema") != "oasis_v41_rgb_backend_report"
            or report.get("schema_version") != 1
            or report.get("status") not in {"PASS", "NO_GO"}
            or result.returncode != expected_returncode
            or report.get("evaluation_groups") != sorted(evaluation)
            or report.get("reference_groups") != sorted(reference)
            or report.get("checkpoint_sha256") != sha256(checkpoint)
            or report.get("source_manifest_sha256") != source_manifest_sha256
            or report.get("source_latents_sha256") != source_latents_sha256
            or report.get("gate_scale") != 1.0
            or report.get("base_seed") != 7120713
            or report.get("ddim_steps") != 10
            or report.get("context_frames") != 8
            or report.get("window_mode") != "exact"
            or report.get("sampler") != "ddim"
            or report.get("screen_mode") is not True
            or report.get("mean_mae_limit") != 25.0
            or report.get("max_destroyed_mae_limit") != 45.0
            or sha256(manifest_path) != source_manifest_sha256
            or sha256(latents_path) != source_latents_sha256):
        raise RuntimeError("frozen RGB backend report identity changed")
    comparisons = project_backend_comparisons(report, evaluation)
    evidence = {
        "schema": "oasis_v41_rgb_fold_evidence",
        "schema_version": 1,
        "evaluation_groups": list(evaluation),
        "reference_groups": list(reference),
        "source_manifest_sha256": source_manifest_sha256,
        "source_latents_sha256": source_latents_sha256,
        "checkpoint_sha256": sha256(checkpoint),
        "backend": {
            "path": str(BACKEND.relative_to(ROOT)),
            "sha256": sha256(BACKEND),
            "report_path": str(report_path.relative_to(ROOT)),
            "report_sha256": sha256(report_path),
            "returncode": result.returncode,
        },
        "comparisons": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8")
    print(json.dumps(evidence, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
