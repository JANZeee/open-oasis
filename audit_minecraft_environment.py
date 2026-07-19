"""Read-only Minecraft Java environment audit for the recorder project.

The audit deliberately never opens launcher account/profile files.  It reads
only public installation metadata, safe video options, and world NBT records.
Minecraft 26.x stores game rules and world-generation settings in separate
``data/minecraft/*.dat`` files, so legacy level.dat-only checks are incomplete.
"""
from __future__ import annotations

import argparse
import gzip
import json
import shutil
import struct
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path


SAFE_OPTION_KEYS = {
    "enableVsync", "entityDistanceScaling", "fov", "fullscreen", "guiScale",
    "lang", "maxFps", "particles", "renderDistance", "simulationDistance",
    "resourcePacks", "incompatibleResourcePacks",
}
REQUIRED_RULES = {
    "minecraft:advance_time": 0,
    "minecraft:advance_weather": 0,
    "minecraft:random_tick_speed": 0,
    "minecraft:spawn_mobs": 0,
}


class NBTReader:
    """Small big-endian NBT reader sufficient for vanilla level data."""

    def __init__(self, data: bytes):
        self.data = data
        self.offset = 0

    def take(self, size: int) -> bytes:
        value = self.data[self.offset:self.offset + size]
        if len(value) != size:
            raise EOFError(f"NBT truncated at {self.offset}: need {size} bytes")
        self.offset += size
        return value

    def number(self, fmt: str):
        return struct.unpack(">" + fmt, self.take(struct.calcsize(">" + fmt)))[0]

    def string(self) -> str:
        return self.take(self.number("H")).decode("utf-8", "strict")

    def payload(self, tag: int):
        if tag == 1:
            return self.number("b")
        if tag == 2:
            return self.number("h")
        if tag == 3:
            return self.number("i")
        if tag == 4:
            return self.number("q")
        if tag == 5:
            return self.number("f")
        if tag == 6:
            return self.number("d")
        if tag == 7:
            return list(self.take(self.number("i")))
        if tag == 8:
            return self.string()
        if tag == 9:
            item_tag = self.number("b")
            count = self.number("i")
            return [self.payload(item_tag) for _ in range(count)]
        if tag == 10:
            result = {}
            while True:
                item_tag = self.number("b")
                if item_tag == 0:
                    return result
                name = self.string()
                result[name] = self.payload(item_tag)
        if tag == 11:
            return [self.number("i") for _ in range(self.number("i"))]
        if tag == 12:
            return [self.number("q") for _ in range(self.number("i"))]
        raise ValueError(f"unsupported NBT tag {tag}")


def load_nbt(path: Path):
    raw = path.read_bytes()
    try:
        raw = gzip.decompress(raw)
    except gzip.BadGzipFile:
        pass
    reader = NBTReader(raw)
    root_tag = reader.number("b")
    if root_tag != 10:
        raise ValueError(f"expected compound root in {path}, got {root_tag}")
    reader.string()  # Root name is conventionally empty and not semantically relevant.
    value = reader.payload(root_tag)
    if reader.offset != len(raw):
        raise ValueError(f"unconsumed NBT bytes in {path}: {len(raw) - reader.offset}")
    return value


def read_options(path: Path):
    result = {}
    if not path.exists():
        return result
    for line in path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        if key in SAFE_OPTION_KEYS:
            result[key] = value
    return result


def fabric_compatibility(version: str):
    """Best-effort read of Fabric's public metadata; failure is a warning."""
    result = {"checked": False, "error": None}
    try:
        with urllib.request.urlopen(
            f"https://meta.fabricmc.net/v2/versions/loader/{version}", timeout=10
        ) as response:
            loader_rows = json.load(response)
        stable = [row["loader"]["version"] for row in loader_rows
                  if row["loader"].get("stable")]
        with urllib.request.urlopen(
            "https://maven.fabricmc.net/net/fabricmc/fabric-api/fabric-api/"
            "maven-metadata.xml", timeout=10
        ) as response:
            root = ET.fromstring(response.read())
        suffix = f"+{version}"
        api_versions = [node.text for node in root.findall("./versioning/versions/version")
                        if node.text and node.text.endswith(suffix)]
        result.update({
            "checked": True,
            "stable_loader_versions": stable,
            "selected_loader_candidate": stable[0] if stable else None,
            "fabric_api_versions_for_game": api_versions[-10:],
            "selected_api_candidate": api_versions[-1] if api_versions else None,
        })
    except Exception as exc:  # Network metadata must not invalidate local-state facts.
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--minecraft-dir",
        type=Path,
        default=Path.home() / "Library/Application Support/minecraft",
    )
    parser.add_argument("--world", default="新的世界")
    parser.add_argument("--expected-version", default="26.2")
    parser.add_argument("--expected-seed", type=int, default=20260713)
    parser.add_argument("--output", type=Path,
                        default=Path("outputs/minecraft_env_audit/report.json"))
    args = parser.parse_args()

    mc = args.minecraft_dir.expanduser().resolve()
    world = mc / "saves" / args.world
    level_path = world / "level.dat"
    game_rules_path = world / "data/minecraft/game_rules.dat"
    world_gen_path = world / "data/minecraft/world_gen_settings.dat"
    required_paths = [mc, level_path, game_rules_path, world_gen_path]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing Minecraft audit inputs: {missing}")

    level_root = load_nbt(level_path)
    level = level_root.get("Data", level_root)
    game_rules_root = load_nbt(game_rules_path)
    game_rules = game_rules_root.get("data", game_rules_root)
    world_gen_root = load_nbt(world_gen_path)
    world_gen = world_gen_root.get("data", world_gen_root)

    world_version = str((level.get("Version") or {}).get("Name", ""))
    version_json = mc / "versions" / world_version / f"{world_version}.json"
    version_meta = json.loads(version_json.read_text(encoding="utf-8"))
    dimensions = world_gen.get("dimensions") or {}
    overworld = dimensions.get("minecraft:overworld") or {}
    generator = overworld.get("generator") or {}

    runtime_candidates = sorted((mc / "runtime").glob("**/bin/java"))
    runtime = runtime_candidates[0] if runtime_candidates else None
    java_line = None
    if runtime:
        proc = subprocess.run([str(runtime), "-version"], check=True,
                              capture_output=True, text=True)
        java_line = (proc.stderr or proc.stdout).splitlines()[0]

    checks = {
        "world_version_is_expected_release": (
            world_version == args.expected_version
            and version_meta.get("type") == "release"
            and not bool((level.get("Version") or {}).get("Snapshot"))
        ),
        "creative_mode": int(level.get("GameType", -1)) == 1,
        "peaceful_difficulty": (
            (level.get("difficulty_settings") or {}).get("difficulty") == "peaceful"
        ),
        "commands_enabled": bool(level.get("allowCommands")),
        "flat_overworld": generator.get("type") == "minecraft:flat",
        "expected_seed": int(world_gen.get("seed", -1)) == args.expected_seed,
        "structures_disabled": int(world_gen.get("generate_structures", -1)) == 0,
        "bonus_chest_disabled": int(world_gen.get("bonus_chest", -1)) == 0,
        "required_game_rules": all(game_rules.get(key) == value
                                   for key, value in REQUIRED_RULES.items()),
        "no_installed_mod_jars": not any((mc / "mods").glob("*.jar")),
        "bundled_java_available": runtime is not None,
    }
    warnings = []
    installed_versions = sorted(path.name for path in (mc / "versions").iterdir()
                                if path.is_dir())
    snapshots = [name for name in installed_versions if "snapshot" in name.lower()]
    if snapshots:
        warnings.append(f"snapshot versions installed but must not be used: {snapshots}")
    if not args.world.isascii():
        warnings.append("world folder is non-ASCII; Stage 2 will use an isolated ASCII game directory")
    options = read_options(mc / "options.txt")
    warnings.append("capture resolution/FOV/render settings are not frozen yet; Stage 2 owns them")
    java_running = subprocess.run(["pgrep", "-x", "java"], capture_output=True).returncode == 0
    if java_running:
        warnings.append("Minecraft Java process is running; save and quit before Stage 2 writes")

    total, used, free = shutil.disk_usage(mc)
    fabric = fabric_compatibility(args.expected_version)
    if not fabric["checked"]:
        warnings.append("Fabric metadata check unavailable; recheck before installation")

    report = {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "audit_time_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "read-only; launcher account/profile files excluded",
        "minecraft": {
            "directory": str(mc),
            "installed_versions": installed_versions,
            "world_folder": args.world,
            "world_level_name": level.get("LevelName"),
            "world_version": world_version,
            "data_version": level.get("DataVersion"),
            "version_type": version_meta.get("type"),
            "required_java_major": (version_meta.get("javaVersion") or {}).get("majorVersion"),
            "bundled_java": str(runtime) if runtime else None,
            "bundled_java_version_line": java_line,
            "options_safe_subset": options,
        },
        "world": {
            "game_type": level.get("GameType"),
            "difficulty_settings": level.get("difficulty_settings"),
            "allow_commands": level.get("allowCommands"),
            "seed": world_gen.get("seed"),
            "generate_structures": world_gen.get("generate_structures"),
            "bonus_chest": world_gen.get("bonus_chest"),
            "overworld_generator": generator.get("type"),
            "relevant_game_rules": {key: game_rules.get(key) for key in REQUIRED_RULES},
        },
        "fabric": fabric,
        "disk": {
            "total_gib": round(total / 2**30, 2),
            "used_gib": round(used / 2**30, 2),
            "free_gib": round(free / 2**30, 2),
        },
        "checks": checks,
        "warnings": warnings,
        "stage_2_ready_after_game_exit": all(checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
