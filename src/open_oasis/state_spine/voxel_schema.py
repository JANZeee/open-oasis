"""Single source of truth for State Spine action, block, tool, and item semantics."""

ACTION_KEYS = [
    "inventory", "ESC", "hotbar.1", "hotbar.2", "hotbar.3", "hotbar.4",
    "hotbar.5", "hotbar.6", "hotbar.7", "hotbar.8", "hotbar.9",
    "forward", "back", "left", "right", "cameraX", "cameraY", "jump",
    "sneak", "sprint", "swapHands", "attack", "use", "pickItem", "drop",
]
KEY_IDX = {name: i for i, name in enumerate(ACTION_KEYS)}

BLOCK_NAMES = {0: "air", 1: "grass", 2: "dirt", 3: "stone", 4: "wood", 5: "sand"}
TOOL_NAMES = {0: "none", 1: "shovel", 2: "pickaxe", 3: "axe"}
CORRECT_TOOL = {2: 1, 3: 2, 4: 3, 5: 1}

# Runtime/presentation hotbar. Slot 9 was previously "empty" and is now the
# explicit axe slot. This is separate from the immutable dataset-v1 encoding.
HOTBAR_ITEMS = ("block", "sword", "torch", "shovel", "food",
                "pickaxe", "map", "bow", "axe")
CANONICAL_HOTBAR_TO_TOOL = {1: 0, 2: 0, 3: 0, 4: 1, 5: 0,
                            6: 2, 7: 0, 8: 0, 9: 3}
DATASET_V1_HOTBAR_TO_TOOL = {1: 1, 2: 2, 3: 3, 4: 0, 5: 0,
                             6: 0, 7: 0, 8: 0, 9: 0}
HOTBAR_PROFILES = {
    "canonical": CANONICAL_HOTBAR_TO_TOOL,
    "dataset_v1": DATASET_V1_HOTBAR_TO_TOOL,
}


def tool_for_hotbar(slot, profile="canonical"):
    if profile not in HOTBAR_PROFILES:
        raise ValueError(f"unknown hotbar profile {profile!r}")
    slot = int(slot)
    if slot not in range(1, 10):
        raise ValueError(f"hotbar slot must be 1..9, got {slot}")
    return HOTBAR_PROFILES[profile][slot]


def hotbar_for_tool(tool_id, profile="canonical"):
    tool_id = int(tool_id)
    if tool_id not in TOOL_NAMES:
        raise ValueError(f"unknown tool id {tool_id}")
    matches = [slot for slot, tool in HOTBAR_PROFILES[profile].items() if tool == tool_id]
    if tool_id == 0:
        return matches[0]
    if len(matches) != 1:
        raise ValueError(f"profile {profile!r} has no unique slot for tool {tool_id}")
    return matches[0]
