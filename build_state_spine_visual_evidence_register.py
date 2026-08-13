#!/usr/bin/env python3
"""Build a read-only visual evidence register from canonical H12/H13/H15 reports.

This script never loads OASIS, VAE, checkpoints, caches, R/E RGB frames, or Test
data.  It only consolidates already-scored JSON reports and their already-made
contact sheets into a release/paper-facing artifact.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs/state_spine_visual_evidence_register_20260813"
H12 = ROOT / "outputs/state_spine_h12_multianchor_map_r2/report.json"
H13 = ROOT / "outputs/state_spine_h13_twostream_outside_lock_dev_r1/report.json"
H15 = ROOT / "outputs/state_spine_h15_reference_boundary_dev_r1/report_status_fixed.json"
SHEETS = (
    ("H12 | version-selected noisy map | fixed scene train gate (NO-GO: placed locality)",
     ROOT / "outputs/state_spine_h12_multianchor_map_r2/h12_multianchor_routing_contact.png"),
    ("H13 | two-stream outside lock | H12 Dev R/E (NO-GO: placed inner boundary)",
     ROOT / "outputs/state_spine_h13_twostream_outside_lock_dev_r1/h13_twostream_contact.png"),
    ("H15 | 238,914-param residual Coupler | fresh Dev R/E (NO-GO: weak boundary gain)",
     ROOT / "outputs/state_spine_h15_reference_boundary_dev_r1/h15_reference_boundary_dev_contact.png"),
)


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def ratio(before: float, after: float) -> float:
    return (before - after) / before


def require(value: object, label: str) -> object:
    if value is None:
        raise RuntimeError(f"missing {label}")
    return value


def build_rows(h12: dict, h13: dict, h15: dict) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for version, name in (("1", "destroyed"), ("2", "placed")):
        item = h12["aggregate_by_state"][version]
        rows.append({
            "experiment": "H12", "state": name, "comparison": "noisy-map vs Frozen OASIS",
            "frames": item["frames"], "baseline_roi_mae": item["baseline_rgb_roi_mae_mean"],
            "candidate_roi_mae": item["noisy_map_rgb_roi_mae_mean"],
            "roi_reduction": item["roi_mae_relative_reduction_mean"],
            "inner_boundary_reduction": None,
            "outside_change": item["outside_paired_change_mae_mean"],
            "decision": "partial: ROI passes; placed locality fails" if name == "placed" else "partial: ROI/locality pass",
        })
    for version, name in (("1", "destroyed"), ("2", "placed")):
        item = h13["aggregate_by_lifecycle_version"][version]
        baseline = item["frozen_oasis"]
        candidate = item["outside_lock"]
        map_only = item["map_only"]
        paired = item["outside_lock_paired"]
        rows.append({
            "experiment": "H13", "state": name, "comparison": "outside-lock vs Frozen OASIS",
            "frames": candidate["frames"], "baseline_roi_mae": baseline["frozen_oasis_rgb_roi_mae_mean"],
            "candidate_roi_mae": candidate["outside_lock_rgb_roi_mae_mean"],
            "roi_reduction": candidate["roi_mae_relative_reduction_mean"],
            "inner_boundary_reduction": ratio(map_only["rgb_inner_0_5_mae_mean"], candidate["rgb_inner_0_5_mae_mean"]),
            "outside_change": paired["outside_paired_change_mae"],
            "decision": "partial: locality passes; placed inner boundary fails" if name == "placed" else "partial: ROI/locality/boundary pass",
        })
    for version, name in (("0", "intact"), ("1", "destroyed"), ("2", "placed")):
        item = h15["aggregate_by_lifecycle_version"][version]
        baseline = item["expanded_support_map_only"]
        candidate = item["full_h15_coupler"]
        paired = item["paired_vs_expanded_support_map_only"]["full_h15_coupler"]
        rows.append({
            "experiment": "H15", "state": name, "comparison": "full Coupler vs expanded map-only",
            "frames": candidate["frames"], "baseline_roi_mae": baseline["rgb_roi_mae_mean"],
            "candidate_roi_mae": candidate["rgb_roi_mae_mean"],
            "roi_reduction": ratio(baseline["rgb_roi_mae_mean"], candidate["rgb_roi_mae_mean"]),
            "inner_boundary_reduction": ratio(baseline["rgb_inner_0_5_mae_mean"], candidate["rgb_inner_0_5_mae_mean"]),
            "outside_change": paired["far_outside_paired_change_mae_mean"],
            "decision": "NO-GO: <5% placed inner-boundary improvement",
        })
    return rows


def make_contact() -> None:
    panels: list[Image.Image] = []
    font_fill = "black"
    for label, path in SHEETS:
        if not path.exists():
            raise RuntimeError(f"missing contact sheet: {path}")
        image = Image.open(path).convert("RGB")
        target_width = 1200
        target_height = round(image.height * target_width / image.width)
        image = image.resize((target_width, target_height))
        panel = Image.new("RGB", (target_width, target_height + 30), "white")
        panel.paste(image, (0, 30))
        ImageDraw.Draw(panel).text((8, 8), label, fill=font_fill)
        panels.append(panel)
    canvas = Image.new("RGB", (1200, sum(panel.height for panel in panels)), "white")
    top = 0
    for panel in panels:
        canvas.paste(panel, (0, top))
        top += panel.height
    canvas.save(OUTPUT / "visual_evidence_contact.png")


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    h12, h13, h15 = load(H12), load(H13), load(H15)
    rows = build_rows(h12, h13, h15)
    evidence = {
        "register_version": "2026-08-13",
        "read_only_inputs": [str(path.relative_to(ROOT)) for path in (H12, H13, H15)],
        "test_accessed": False,
        "new_oasis_or_vae_calls": False,
        "new_training": False,
        "scope_warning": (
            "Rows use different fixed-scene development protocols and must not be pooled as a generalization study."
        ),
        "rows": rows,
        "canonical_status": {
            "H12": h12["status"],
            "H13": h13["status"],
            "H15": h15["status"],
        },
    }
    (OUTPUT / "visual_evidence_summary.json").write_text(json.dumps(evidence, indent=2) + "\n")
    fields = list(rows[0])
    with (OUTPUT / "visual_evidence_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    make_contact()
    print(json.dumps({"output": str(OUTPUT), "row_count": len(rows),
                      "statuses": evidence["canonical_status"]}, indent=2))


if __name__ == "__main__":
    main()
