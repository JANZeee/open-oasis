"""M1 acceptance: authoritative single proxy block + paired Oasis isolation."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from bridge_runtime import ProxyBridgeRuntime
from bridge_state import BRIDGE_STATE_SCHEMA_VERSION
from hybrid_renderer import HybridRenderer, HybridUIState
from oasis_engine import OasisEngine
from proxy_block_renderer import ProxyBlockRenderer
from video_io import write_video
from voxel_schema import KEY_IDX


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/proxy_closed_loop"


def action(slot=None, attack=False, yaw=0.0, pitch=0.0):
    a = np.zeros(25, np.float32)
    if slot is not None:
        a[KEY_IDX[f"hotbar.{slot}"]] = 1
    a[KEY_IDX["attack"]] = float(attack)
    a[KEY_IDX["cameraY"]] = float(yaw)
    a[KEY_IDX["cameraX"]] = float(pitch)
    return a


def count_events(transitions, kind):
    return sum(event.kind == kind for t in transitions for event in t.result.events)


def state_row(transition):
    s = transition.snapshot
    return {
        "version": s["state_version"], "present": s["target_present"],
        "visible": s["target_projection"]["visible"],
        "instance": s["target_instance_id"], "progress": s["break_progress"],
        "inventory": {str(k): int(v) for k, v in s["inventory"].items()},
        "events": [event.kind for event in transition.result.events],
    }


def run_fast_cases():
    cases = {}
    bridge_times = []

    runtime = ProxyBridgeRuntime()
    transitions = [runtime.last_transition]
    for _ in range(4):  # fourth attack must not duplicate destroy/inventory.
        transitions.append(runtime.step(action(attack=True)))
    correct = {
        "pass": (not runtime.bridge.target_present
                 and runtime.bridge.inventory == {2: 1}
                 and count_events(transitions, "block_destroyed") == 1
                 and count_events(transitions, "block_damaged") == 3),
        "states": [state_row(t) for t in transitions],
        "destroy_events": count_events(transitions, "block_destroyed"),
        "inventory": runtime.bridge.inventory,
    }
    bridge_times += [t.result.step_ms for t in transitions[1:]]
    cases["correct_tool"] = correct

    runtime = ProxyBridgeRuntime()
    transitions = [runtime.step(action(slot=6))]
    transitions += [runtime.step(action(attack=True)) for _ in range(5)]
    cases["wrong_tool"] = {
        "pass": (runtime.bridge.target_present and runtime.bridge.inventory == {}
                 and count_events(transitions, "block_destroyed") == 0
                 and abs(runtime.bridge.break_progress - 0.4) < 1e-6),
        "states": [state_row(t) for t in transitions],
    }
    bridge_times += [t.result.step_ms for t in transitions]

    runtime = ProxyBridgeRuntime()
    transitions = [runtime.step(action()) for _ in range(4)]
    cases["no_attack"] = {
        "pass": (runtime.bridge.target_present and runtime.bridge.inventory == {}
                 and runtime.bridge.break_progress == 0
                 and count_events(transitions, "block_damaged") == 0),
        "states": [state_row(t) for t in transitions],
    }
    bridge_times += [t.result.step_ms for t in transitions]

    runtime = ProxyBridgeRuntime()
    transitions = [runtime.step(action(attack=True)) for _ in range(3)]
    transitions += [runtime.step(action(yaw=.30)) for _ in range(8)]
    away_visible = runtime.last_transition.snapshot["target_projection"]["visible"]
    transitions += [runtime.step(action(yaw=-.30)) for _ in range(8)]
    returned = runtime.last_transition.snapshot
    cases["destroy_turn_return"] = {
        "pass": (not away_visible and not returned["target_present"]
                 and not returned["target_projection"]["visible"]
                 and returned["inventory"] == {2: 1}
                 and count_events(transitions, "block_destroyed") == 1
                 and abs(float(returned["camera"][3])) < 1e-6),
        "away_visible": away_visible, "returned": state_row(runtime.last_transition),
    }
    bridge_times += [t.result.step_ms for t in transitions]

    runtime = ProxyBridgeRuntime()
    instance = runtime.bridge.target_instance_id
    transitions = [runtime.step(action(yaw=.30)) for _ in range(8)]
    away_visible = runtime.last_transition.snapshot["target_projection"]["visible"]
    transitions += [runtime.step(action(yaw=-.30)) for _ in range(8)]
    returned = runtime.last_transition.snapshot
    cases["intact_turn_return"] = {
        "pass": (not away_visible and returned["target_present"]
                 and returned["target_projection"]["visible"]
                 and returned["target_instance_id"] == instance
                 and abs(float(returned["camera"][3])) < 1e-6),
        "away_visible": away_visible, "returned": state_row(runtime.last_transition),
    }
    bridge_times += [t.result.step_ms for t in transitions]

    runtime = ProxyBridgeRuntime()
    for _ in range(3):
        runtime.step(action(attack=True))
    assert not runtime.bridge.target_present
    reset = runtime.reset()
    cases["reset"] = {
        "pass": (reset.snapshot["target_present"] and reset.snapshot["inventory"] == {}
                 and reset.snapshot["state_version"] == 0 and not reset.result.events
                 and reset.snapshot["break_progress"] == 0),
        "state": state_row(reset),
    }
    return cases, bridge_times


def make_demo_fast(world_frame):
    renderer = ProxyBlockRenderer()
    hybrid = HybridRenderer()
    frames, render_times = [], []
    for destroy in (True, False):
        runtime = ProxyBridgeRuntime()
        script = ([action(attack=True)] * 3 if destroy else []) + \
                 [action(yaw=.30)] * 8 + [action(yaw=-.30)] * 8
        frames.append(hybrid.compose(
            renderer.compose(world_frame, runtime.last_transition.snapshot,
                             runtime.last_transition.result).frame,
            HybridUIState(selected_slot=3, inventory={}), len(frames)))
        for a in script:
            transition = runtime.step(a)
            rendered = renderer.compose(world_frame, transition.snapshot, transition.result)
            render_times.append(rendered.render_ms)
            ui = HybridUIState(
                selected_slot=transition.snapshot["selected_hotbar_slot"] - 1,
                attack=any(e.kind == "block_damaged" for e in transition.result.events),
                inventory=dict(transition.snapshot["inventory"]))
            frame = hybrid.compose(rendered.frame, ui, len(frames))
            label = "DESTROYED: STAYS ABSENT" if destroy else "INTACT: SAME INSTANCE RETURNS"
            cv2.putText(frame, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            frames.append(frame)
    return frames, render_times


def paired_oasis(world_frame):
    torch.manual_seed(0)
    eng = OasisEngine(context_frames=8, ddim_steps=4, window_mode="stream",
                      context_noise=True, sampler="dpm2m", stab_t=50)
    eng.base_seed = 0
    script = [action()] * 2 + [action(attack=True)] * 3 + [action(yaw=.12)] * 5
    eng.reset("sample_data/seed_open_field.png")
    baseline = []
    for a in script:
        result = eng.step(torch.from_numpy(a))
        baseline.append((result["frame"].copy(), eng.latents.cpu().clone()))

    adapter = eng.install_state_adapter(64, 128)
    eng.reset("sample_data/seed_open_field.png")
    runtime = ProxyBridgeRuntime()
    proxy_renderer = ProxyBlockRenderer()
    hybrid = HybridRenderer()
    rows, demo_frames, proxy_times, compose_times = [], [], [], []
    world_equal = latent_equal = align_ok = compose_immutable = allowed_ok = True
    for i, a in enumerate(script):
        transition = runtime.step(a)
        eng.set_next_state_condition(transition.vector)
        result = eng.step(torch.from_numpy(transition.action))
        ref_frame, ref_latent = baseline[i]
        frame_equal = np.array_equal(ref_frame, result["frame"])
        latent_diff = float((ref_latent - eng.latents.cpu()).abs().max())
        world_equal &= frame_equal
        latent_equal &= latent_diff == 0
        align = (eng.latents.shape[1] == eng.actions.shape[1]
                 == eng.state_conditions.shape[1])
        align_ok &= align
        source = result["frame"].copy()
        rendered = proxy_renderer.compose(result["frame"], transition.snapshot,
                                          transition.result)
        proxy_times.append(rendered.render_ms)
        compose_immutable &= np.array_equal(source, result["frame"])
        ui = HybridUIState(
            selected_slot=transition.snapshot["selected_hotbar_slot"] - 1,
            attack=any(e.kind == "block_damaged" for e in transition.result.events),
            inventory=dict(transition.snapshot["inventory"]))
        t0 = time.perf_counter()
        presented = hybrid.compose(rendered.frame, ui, i)
        compose_times.append((time.perf_counter() - t0) * 1000)
        changed = np.any(presented != result["frame"], axis=2)
        allowed = (rendered.mask > 0) | (hybrid.allowed_mask() > 0)
        outside = int(np.count_nonzero(changed & ~allowed))
        allowed_ok &= outside == 0
        demo_frames.append(presented)
        rows.append({
            "frame": i + 1, "world_equal": frame_equal,
            "latent_max_abs_diff": latent_diff, "aligned": align,
            "outside_allowed_pixels": outside,
            "state_version": transition.snapshot["state_version"],
            "target_present": transition.snapshot["target_present"],
            "target_visible": transition.snapshot["target_projection"]["visible"],
            "break_progress": transition.snapshot["break_progress"],
            "events": [e.kind for e in transition.result.events],
        })
    return {
        "pass": (world_equal and latent_equal and align_ok and compose_immutable
                 and allowed_ok and float(adapter.gate.detach()) == 0.0),
        "world_frames_bitwise_equal": world_equal,
        "latents_bitwise_equal": latent_equal,
        "alignment_ok": align_ok, "crossed_context_8": len(script) >= 8,
        "compose_input_unchanged": compose_immutable,
        "pixels_within_allowed_masks": allowed_ok,
        "adapter_gate": float(adapter.gate.detach()), "frames": rows,
        "proxy_ms_p50": float(np.percentile(proxy_times, 50)),
        "proxy_ms_p95": float(np.percentile(proxy_times, 95)),
        "compose_ms_p50": float(np.percentile(compose_times, 50)),
        "compose_ms_p95": float(np.percentile(compose_times, 95)),
    }, demo_frames


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases, bridge_times = run_fast_cases()
    if not all(case["pass"] for case in cases.values()):
        raise RuntimeError(f"fast closed-loop cases failed: {cases}")
    world_frame = cv2.cvtColor(cv2.imread(str(ROOT / "sample_data/seed_open_field.png")),
                               cv2.COLOR_BGR2RGB)
    fast_frames, render_times = make_demo_fast(world_frame)
    paired, paired_frames = paired_oasis(world_frame)
    if not paired["pass"]:
        raise RuntimeError(f"paired isolation failed: {paired}")
    all_frames = paired_frames + fast_frames
    video = write_video(OUT / "demo.mp4", all_frames, fps=8)
    picks = np.linspace(0, len(all_frames) - 1, 8, dtype=int)
    thumbs = [cv2.resize(all_frames[i], (320, 180)) for i in picks]
    contact = np.vstack([np.hstack(thumbs[:4]), np.hstack(thumbs[4:])])
    cv2.imwrite(str(OUT / "contact.png"), cv2.cvtColor(contact, cv2.COLOR_RGB2BGR))
    run_config = {
        "seed": 0, "ctx": 8, "steps": 4, "sampler": "dpm2m",
        "window": "stream", "context_noise": True, "stab_t": 50,
        "state_adapter": "installed, untrained, gate=0",
        "raw_kv_memory": False,
    }
    report = {
        "status": "PASS", "schema_version": BRIDGE_STATE_SCHEMA_VERSION,
        "seed": run_config["seed"], "config": run_config,
        "scope": "single proxy block; yaw/pitch only; traditional occlusion approximation",
        "cases": cases, "paired_isolation": paired,
        "performance": {
            "bridge_step_ms_p50": float(np.percentile(bridge_times, 50)),
            "bridge_step_ms_p95": float(np.percentile(bridge_times, 95)),
            "proxy_render_ms_p50": float(np.percentile(render_times, 50)),
            "proxy_render_ms_p95": float(np.percentile(render_times, 95)),
            "total_interaction_overhead_ms_p50": float(
                np.percentile(bridge_times, 50) + paired["proxy_ms_p50"]
                + paired["compose_ms_p50"]),
            "total_interaction_overhead_ms_p95": float(
                np.percentile(bridge_times, 95) + paired["proxy_ms_p95"]
                + paired["compose_ms_p95"]),
            "total_scope": "Bridge step + proxy render + HybridRenderer compose; excludes Oasis",
        },
        "video": video,
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    manifest = {
        **run_config, "schema_version": BRIDGE_STATE_SCHEMA_VERSION,
        "demo_frames": len(all_frames), "record_fps": 8,
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
