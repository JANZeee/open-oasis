# OASIS Recorder (Stage 2)

Client-only Fabric mod for the local Open-OASIS recorder. This directory is
locked to Minecraft Java `26.2`, Fabric Loader `0.19.3`, Fabric API
`0.154.2+26.2`, Java 25, and Gradle 9.5.1.

The baseline is FabricMC's official `fabric-example-mod` branch `26.2`, commit
`9727a3922c0d01150caf403cc35ba6691db061ea`.

## Safety and scope

- The mod does not read launcher accounts, tokens, chat, or multiplayer data.
- It is client-only and intended for a dedicated local single-player world.
- Capture is disabled by default in a normal Launcher profile.
- The Loom development client explicitly enables capture with the system
  property `-Doasis.recorder.enabled=true`.
- The Loom smoke run also aims downward during warm-up to exercise block
  raycasts. That development-only switch is absent from the Launcher profile.
- `run/`, Gradle caches, builds, and captured sessions are git-ignored.

## Build

Use Minecraft's bundled Apple Silicon Java 25 runtime:

```bash
./gradle_mc.sh clean build
```

The remapped mod jar is written under `build/libs/`.

## Automated metadata smoke test

The development run uses an isolated `run/` directory, opens the dedicated
`OASIS_RECORDER_DEV` world at a 640×360 logical window, waits 40 warm-up ticks,
and exits cleanly after the requested number of recorded client ticks:

```bash
./gradle_mc.sh runClient -PrecorderMaxTicks=80
```

The session is written to `run/oasis_recorder/sessions/`. Stage 2 records only
tick/frame metadata, camera pose, player pose, center raycast and viewport.
RGB/depth/masks are explicitly deferred until this alignment layer passes.

## Official Launcher profile

The isolated profile is named `OASIS Recorder 26.2`. It uses
`official_run/` as its game directory, contains a separate copy of the test
world, and enables recording without modifying the normal Minecraft profile or
the original world.

To perform the first authenticated live check:

1. Open the official Minecraft Launcher and select `OASIS Recorder 26.2`.
2. Start the game and enter `OASIS_RECORDER_DEV`.
3. Look at the ground and then at the horizon for a few seconds.
4. Save and quit normally, then quit the Launcher.

The session will appear under `official_run/oasis_recorder/sessions/`. Stage 3A
records a clean 640×360 world RGB candidate every three client ticks together
with its exact render-frame and tick indices. It still does not control the
player. Stage 3B also records START-tick key states, a clearly labelled derived
25-dimensional action vector, a palette-compressed 5×7×7 local voxel snapshot,
and one attack-locked voxel identity/version stream. Raw mouse deltas, exact
OASIS-normalized actions, depth, and masks remain deferred.
