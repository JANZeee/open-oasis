"""Validate the isolated official-Launcher installation without reading accounts."""
from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MINECRAFT_DIR = Path.home() / "Library/Application Support/minecraft"
PROFILE_KEY = "fabric-loader-26.2"
GAME_DIR = ROOT / "minecraft_recorder_mod/official_run"
OUTPUT = ROOT / "outputs/minecraft_recorder_install/report.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def mod_metadata(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        return json.loads(archive.read("fabric.mod.json"))


def main() -> None:
    # This file contains launch configuration but no account tokens. Only the
    # dedicated profile and allow-listed fields are selected for the report.
    profiles_path = MINECRAFT_DIR / "launcher_profiles.json"
    profiles = json.loads(profiles_path.read_text(encoding="utf-8"))
    profile = profiles.get("profiles", {}).get(PROFILE_KEY, {})

    recorder_jar = GAME_DIR / "mods/oasis-recorder-0.1.0.jar"
    fabric_api_jar = GAME_DIR / "mods/fabric-api-0.154.2+26.2.jar"
    loader_json = MINECRAFT_DIR / "versions/fabric-loader-0.19.3-26.2/fabric-loader-0.19.3-26.2.json"
    world_level = GAME_DIR / "saves/OASIS_RECORDER_DEV/level.dat"
    java_args = profile.get("javaArgs", "")

    recorder_metadata = mod_metadata(recorder_jar) if recorder_jar.is_file() else {}
    resolution = profile.get("resolution", {})
    checks = {
        "dedicated_profile_exists": bool(profile),
        "profile_name_correct": profile.get("name") == "OASIS Recorder 26.2",
        "loader_version_locked": profile.get("lastVersionId") == "fabric-loader-0.19.3-26.2"
                                 and loader_json.is_file(),
        "game_directory_isolated": profile.get("gameDir") == str(GAME_DIR),
        "resolution_640x360": resolution.get("width") == 640
                              and resolution.get("height") == 360,
        "capture_explicitly_enabled": "-Doasis.recorder.enabled=true" in java_args,
        "warmup_configured": "-Doasis.recorder.warmup_ticks=40" in java_args,
        "rgb_capture_configured": "-Doasis.recorder.capture_rgb=true" in java_args
                                  and "-Doasis.recorder.rgb_interval_ticks=3" in java_args
                                  and "-Doasis.recorder.rgb_downscale=2" in java_args,
        "development_controls_absent": "smoke_look_down" not in java_args
                                       and "smoke_attack" not in java_args
                                       and "max_ticks" not in java_args,
        "memory_limit_appropriate": "-Xmx4G" in java_args,
        "recorder_jar_present": recorder_jar.is_file(),
        "recorder_metadata_correct": recorder_metadata.get("id") == "oasis_recorder"
                                     and recorder_metadata.get("version") == "0.1.0"
                                     and recorder_metadata.get("environment") == "client",
        "fabric_api_jar_present": fabric_api_jar.is_file(),
        "isolated_world_present": world_level.is_file(),
    }

    artifacts = {}
    for name, path in (("recorder_jar", recorder_jar), ("fabric_api_jar", fabric_api_jar)):
        if path.is_file():
            artifacts[name] = {
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }

    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "scope": "Dedicated local Launcher profile only; no account or token files read",
        "profile": {
            "key": PROFILE_KEY,
            "name": profile.get("name"),
            "last_version_id": profile.get("lastVersionId"),
            "game_dir": profile.get("gameDir"),
            "resolution": resolution,
            "java_args": java_args,
        },
        "artifacts": artifacts,
        "checks": checks,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                      encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
