package ai.openoasis.recorder;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.mojang.blaze3d.buffers.GpuBuffer;
import com.mojang.blaze3d.buffers.GpuBufferSlice;
import com.mojang.blaze3d.systems.RenderSystem;
import com.mojang.blaze3d.textures.GpuTexture;
import net.fabricmc.fabric.api.client.rendering.v1.level.LevelRenderContext;
import net.fabricmc.loader.api.FabricLoader;
import net.minecraft.client.Camera;
import net.minecraft.client.Minecraft;
import net.minecraft.client.Screenshot;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;
import net.minecraft.world.level.ClipContext;
import net.minecraft.util.Mth;
import org.joml.Quaternionf;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Instant;
import java.time.ZoneOffset;
import java.time.format.DateTimeFormatter;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Minimal Stage-2 metadata recorder.
 *
 * <p>This class intentionally does not capture RGB yet.  It first proves that
 * client ticks, rendered frames, camera pose and center raycast can be recorded
 * with explicit counters and fail-closed I/O semantics.  RGB/depth/masks are
 * added only after this metadata alignment is validated in a live run.</p>
 */
public final class RecorderSession implements AutoCloseable {
    /** Schema v2 adds explicit scripted-camera labels without reinterpreting v1. */
    public static final int SCHEMA_VERSION = 2;
    private static final Gson GSON = new GsonBuilder().disableHtmlEscaping().create();
    private static final DateTimeFormatter SESSION_TIME =
            DateTimeFormatter.ofPattern("yyyyMMdd'T'HHmmss.SSS'Z'")
                    .withLocale(Locale.ROOT).withZone(ZoneOffset.UTC);

    private final Path directory;
    private final Path manifestPath;
    private final BufferedWriter tickWriter;
    private final BufferedWriter frameWriter;
    private final BufferedWriter rgbWriter;
    private final BufferedWriter rgbDropWriter;
    private final BufferedWriter depthWriter;
    private final BufferedWriter depthDropWriter;
    /** Optional H6-1 target-volume ray labels, sampled only inside its projected ROI. */
    private final BufferedWriter surfaceRoiWriter;
    private final Path rgbDirectory;
    private final boolean captureRgb;
    private final int rgbIntervalTicks;
    private final int rgbDownscale;
    private final boolean captureDepth;
    private final int depthIntervalTicks;
    private final int depthDownscale;
    private final boolean captureSurfaceRoi;
    private final int surfaceRoiIntervalTicks;
    private final int surfaceRoiPhaseTicks;
    private final int surfaceRoiMinimumStride;
    private final int surfaceRoiMaximumGridSide;
    /** Optional sparse world-coordinate map; never written once per tick. */
    private final boolean captureSceneVoxels;
    private final int sceneVoxelRadiusXZ;
    private final int sceneVoxelHalfHeight;
    private final int sceneVoxelWarmupTicks;
    /**
     * Optional stable-state geometry anchors.  Unlike lifecycle-change
     * sidecars, these preserve the camera/tick metadata of a declared hold
     * frame.  They are sparse and opt-in.
     */
    private final List<Long> sceneVoxelAnchorTicks;
    private final Instant startedAt;
    private long tickIndex;
    private long frameIndex;
    private long rgbIndex;
    private long rgbDropIndex;
    private long lastRgbTick = -1;
    private long depthIndex, depthDropIndex, lastDepthTick = -1;
    private long surfaceRoiIndex, lastSurfaceRoiTick = -1;
    private boolean rgbCaptureInFlight;
    private boolean depthCaptureInFlight;
    private volatile IOException asynchronousFailure;
    private boolean closed;
    private String previousVoxelFingerprint;
    private long localVoxelStateVersion;
    private boolean previousAttack;
    private BlockPos previousCenterBlockPos;
    private String previousCenterBlockId;
    private BlockPos trackedBlockPos;
    private String trackedBlockId;
    private long trackedBlockVersion;
    private long lastSceneVoxelVersion = Long.MIN_VALUE;
    /** Immutable post-tick state copied for render-frame label metadata. */
    private JsonObject latestTrackedVoxelForFrame;

    private RecorderSession(Path directory, Minecraft client) throws IOException {
        this.directory = directory;
        this.manifestPath = directory.resolve("manifest.json");
        this.startedAt = Instant.now();
        Files.createDirectories(directory);
        this.tickWriter = Files.newBufferedWriter(directory.resolve("ticks.jsonl"),
                StandardCharsets.UTF_8);
        this.frameWriter = Files.newBufferedWriter(directory.resolve("frames.jsonl"),
                StandardCharsets.UTF_8);
        this.captureRgb = Boolean.getBoolean("oasis.recorder.capture_rgb");
        this.rgbIntervalTicks = positiveIntegerProperty("oasis.recorder.rgb_interval_ticks", 3);
        this.rgbDownscale = positiveIntegerProperty("oasis.recorder.rgb_downscale", 2);
        this.captureDepth = Boolean.getBoolean("oasis.recorder.capture_depth");
        this.depthIntervalTicks = positiveIntegerProperty("oasis.recorder.depth_interval_ticks", 4);
        this.depthDownscale = positiveIntegerProperty("oasis.recorder.depth_downscale", 4);
        this.captureSurfaceRoi = Boolean.getBoolean("oasis.recorder.capture_surface_roi");
        this.surfaceRoiIntervalTicks = positiveIntegerProperty(
                "oasis.recorder.surface_roi_interval_ticks", 14);
        this.surfaceRoiPhaseTicks = boundedNonNegativeIntegerProperty(
                "oasis.recorder.surface_roi_phase_ticks", 0,
                surfaceRoiIntervalTicks - 1);
        this.surfaceRoiMinimumStride = positiveIntegerProperty(
                "oasis.recorder.surface_roi_minimum_stride", 4);
        this.surfaceRoiMaximumGridSide = boundedPositiveIntegerProperty(
                "oasis.recorder.surface_roi_maximum_grid_side", 96, 128);
        this.captureSceneVoxels = Boolean.getBoolean("oasis.recorder.capture_scene_voxels");
        this.sceneVoxelRadiusXZ = boundedPositiveIntegerProperty(
                "oasis.recorder.scene_voxel_radius_xz", 16, 32);
        this.sceneVoxelHalfHeight = boundedPositiveIntegerProperty(
                "oasis.recorder.scene_voxel_half_height", 8, 16);
        this.sceneVoxelWarmupTicks = positiveIntegerProperty(
                "oasis.recorder.scene_voxel_warmup_ticks", 6);
        this.sceneVoxelAnchorTicks = nonNegativeTickListProperty(
                "oasis.recorder.scene_voxel_anchor_ticks");
        if (captureRgb) {
            this.rgbDirectory = directory.resolve("rgb");
            Files.createDirectories(rgbDirectory);
            this.rgbWriter = Files.newBufferedWriter(directory.resolve("rgb.jsonl"),
                    StandardCharsets.UTF_8);
            this.rgbDropWriter = Files.newBufferedWriter(directory.resolve("rgb_drops.jsonl"),
                    StandardCharsets.UTF_8);
        } else {
            this.rgbDirectory = null;
            this.rgbWriter = null;
            this.rgbDropWriter = null;
        }
        if (captureDepth) {
            Files.createDirectories(directory.resolve("depth"));
            this.depthWriter = Files.newBufferedWriter(directory.resolve("depth.jsonl"), StandardCharsets.UTF_8);
            this.depthDropWriter = Files.newBufferedWriter(directory.resolve("depth_drops.jsonl"), StandardCharsets.UTF_8);
        } else { this.depthWriter = null; this.depthDropWriter = null; }
        if (captureSurfaceRoi) {
            if (!captureRgb || !ScenarioRunner.enabled()) {
                throw new IllegalArgumentException(
                        "surface ROI labels require controlled RGB collection");
            }
            this.surfaceRoiWriter = Files.newBufferedWriter(
                    directory.resolve("surface_roi.jsonl"), StandardCharsets.UTF_8);
        } else {
            this.surfaceRoiWriter = null;
        }
        if (ScenarioRunner.enabled()) {
            this.trackedBlockPos = ScenarioRunner.TARGET;
            this.trackedBlockId = blockId(client, trackedBlockPos);
        }
        writeManifest(client, false);
    }

    public static RecorderSession open(Minecraft client) throws IOException {
        Path root = FabricLoader.getInstance().getGameDir()
                .resolve("oasis_recorder").resolve("sessions");
        String namespace = System.getProperty("oasis.recorder.session_namespace", "");
        if (!namespace.isBlank()) {
            if (!namespace.matches("[A-Za-z0-9_.-]+")) {
                throw new IllegalArgumentException("unsafe recorder session namespace");
            }
            root = root.resolve(namespace);
        }
        Files.createDirectories(root);
        String base = "session_" + SESSION_TIME.format(Instant.now());
        Path candidate = root.resolve(base);
        int suffix = 1;
        while (Files.exists(candidate)) {
            candidate = root.resolve(base + "_" + suffix++);
        }
        return new RecorderSession(candidate, client);
    }

    public Path directory() {
        return directory;
    }

    public long tickCount() {
        return tickIndex;
    }

    public void recordTick(Minecraft client, InputSnapshot input) throws IOException {
        requireOpen();
        JsonObject row = baseRow("tick", tickIndex, client);
        row.addProperty("input_sample_monotonic_time_ns", input.monotonicTimeNs());
        row.addProperty("state_sample_monotonic_time_ns", System.nanoTime());
        row.addProperty("world_clock", client.level.getOverworldClockTime());
        row.add("player", playerState(client));
        JsonObject centerHit = centerHit(client);
        row.add("center_hit", centerHit);
        row.add("input_state", inputState(input, client));
        row.add("derived_action_25d", derivedAction25d(input, client));
        row.add("camera_command", cameraCommand(input));
        row.add("controller_action_25d", controllerAction25d(input));
        row.add("local_voxels", localVoxels(client));
        JsonObject interactionReceipt = ScenarioRunner.interactionReceipt();
        if (interactionReceipt != null) {
            row.add("interaction_receipt", interactionReceipt);
        }
        JsonObject trackedVoxel = trackedVoxel(client, input, centerHit);
        row.add("tracked_voxel", trackedVoxel);
        writeLine(tickWriter, row);
        // Frame labels must describe the last authoritative tick without
        // calling trackedVoxel() a second time (that mutates transition state).
        latestTrackedVoxelForFrame = trackedVoxel.deepCopy();
        maybeCaptureSceneVoxels(client, trackedVoxel);
        tickIndex++;
        if (tickIndex % 20 == 0) {
            tickWriter.flush();
        }
    }

    private JsonObject inputState(InputSnapshot input, Minecraft client) {
        JsonObject result = new JsonObject();
        result.addProperty("semantics", "sampled_at_start_client_tick");
        result.addProperty("camera_controller_applied_before_input_sample",
                !input.cameraCommandSource().equals("none"));
        result.addProperty("mouse_grabbed", input.mouseGrabbed());
        result.addProperty("inventory", input.inventory());
        result.addProperty("forward", input.forward());
        result.addProperty("back", input.back());
        result.addProperty("left", input.left());
        result.addProperty("right", input.right());
        result.addProperty("jump", input.jump());
        result.addProperty("sneak", input.sneak());
        result.addProperty("sprint", input.sprint());
        result.addProperty("swap_hands", input.swapHands());
        result.addProperty("attack", input.attack());
        result.addProperty("use", input.use());
        result.addProperty("pick_item", input.pickItem());
        result.addProperty("drop", input.drop());
        JsonArray hotbarKeys = new JsonArray();
        for (boolean pressed : input.hotbar()) {
            hotbarKeys.add(pressed);
        }
        result.add("hotbar_keys", hotbarKeys);
        result.addProperty("selected_hotbar_slot", input.selectedHotbarSlot());
        result.addProperty("selected_item_id", input.selectedItemId());
        result.addProperty("selected_item_count", input.selectedItemCount());
        result.addProperty("derived_yaw_delta_deg",
                Mth.wrapDegrees(client.player.getYRot() - input.startYawDeg()));
        result.addProperty("derived_pitch_delta_deg",
                client.player.getXRot() - input.startPitchDeg());
        result.addProperty("raw_mouse_delta_available", false);
        return result;
    }

    private JsonObject cameraCommand(InputSnapshot input) {
        JsonObject result = new JsonObject();
        result.addProperty("source", input.cameraCommandSource());
        result.addProperty("yaw_delta_deg", input.commandedYawDeltaDeg());
        result.addProperty("pitch_delta_deg", input.commandedPitchDeltaDeg());
        result.addProperty("semantics", "deterministic_controller_command_before_input_sample");
        return result;
    }

    private JsonArray derivedAction25d(InputSnapshot input, Minecraft client) {
        JsonArray action = new JsonArray();
        action.add(binary(input.inventory()));
        action.add(0.0F); // ESC is not a held KeyMapping; screen_open is recorded separately.
        for (boolean pressed : input.hotbar()) {
            action.add(binary(pressed));
        }
        action.add(binary(input.forward()));
        action.add(binary(input.back()));
        action.add(binary(input.left()));
        action.add(binary(input.right()));
        action.add(Mth.wrapDegrees(client.player.getYRot() - input.startYawDeg()));
        action.add(client.player.getXRot() - input.startPitchDeg());
        action.add(binary(input.jump()));
        action.add(binary(input.sneak()));
        action.add(binary(input.sprint()));
        action.add(binary(input.swapHands()));
        action.add(binary(input.attack()));
        action.add(binary(input.use()));
        action.add(binary(input.pickItem()));
        action.add(binary(input.drop()));
        return action;
    }

    /**
     * Explicit action label for scripted-camera collection.  It is deliberately
     * separate from derived_action_25d: the latter is retained unchanged for
     * historical sessions, while this vector uses OASIS' camera ordering
     * (cameraX/pitch at 15, cameraY/yaw at 16) and a documented local scale.
     * It is a project controller normalization, not a claim about raw VPT mouse
     * packets.
     */
    private JsonArray controllerAction25d(InputSnapshot input) {
        final float degreesPerUnit = 40.0F;
        JsonArray action = new JsonArray();
        action.add(binary(input.inventory()));
        action.add(0.0F);
        for (boolean pressed : input.hotbar()) {
            action.add(binary(pressed));
        }
        action.add(binary(input.forward()));
        action.add(binary(input.back()));
        action.add(binary(input.left()));
        action.add(binary(input.right()));
        action.add(Mth.clamp(input.commandedPitchDeltaDeg() / degreesPerUnit, -1.0F, 1.0F));
        action.add(Mth.clamp(input.commandedYawDeltaDeg() / degreesPerUnit, -1.0F, 1.0F));
        action.add(binary(input.jump()));
        action.add(binary(input.sneak()));
        action.add(binary(input.sprint()));
        action.add(binary(input.swapHands()));
        action.add(binary(input.attack()));
        action.add(binary(input.use()));
        action.add(binary(input.pickItem()));
        action.add(binary(input.drop()));
        return action;
    }

    private float binary(boolean value) {
        return value ? 1.0F : 0.0F;
    }

    private JsonObject localVoxels(Minecraft client) {
        BlockPos playerBlock = client.player.blockPosition();
        BlockPos origin = playerBlock.offset(-3, -2, -3);
        Map<String, Integer> paletteIndex = new LinkedHashMap<>();
        List<String> blockIds = new ArrayList<>(5 * 7 * 7);
        JsonArray indices = new JsonArray();
        for (int y = 0; y < 5; y++) {
            for (int z = 0; z < 7; z++) {
                for (int x = 0; x < 7; x++) {
                    BlockPos pos = origin.offset(x, y, z);
                    String id = blockId(client, pos);
                    blockIds.add(id);
                    int index = paletteIndex.computeIfAbsent(id, ignored -> paletteIndex.size());
                    indices.add(index);
                }
            }
        }
        String fingerprint = sha256(String.join("\n", blockIds));
        if (previousVoxelFingerprint != null && !previousVoxelFingerprint.equals(fingerprint)) {
            localVoxelStateVersion++;
        }
        previousVoxelFingerprint = fingerprint;

        JsonObject result = new JsonObject();
        result.addProperty("semantics", "post_tick_client_view_of_integrated_server_state");
        result.addProperty("dimension", client.level.dimension().identifier().toString());
        result.add("origin_world_xyz", integerVec3(origin.getX(), origin.getY(), origin.getZ()));
        result.add("shape_yzx", integerVec3(5, 7, 7));
        result.addProperty("flatten_order", "y,z,x;x_fastest");
        JsonArray palette = new JsonArray();
        paletteIndex.keySet().forEach(palette::add);
        result.add("palette", palette);
        result.add("indices", indices);
        result.addProperty("fingerprint_sha256", fingerprint);
        result.addProperty("state_version", localVoxelStateVersion);
        return result;
    }

    /**
     * Write a bounded static voxel map only after the first render warm-up and
     * when the authoritative tracked-object version changes. This sidecar is
     * intended for geometry/visibility supervision, never for direct final
     * frame rendering or a per-tick recorder replacement.
     */
    private void maybeCaptureSceneVoxels(Minecraft client, JsonObject tracked) throws IOException {
        if (!captureSceneVoxels || tickIndex < sceneVoxelWarmupTicks) {
            return;
        }
        // The ordinary interaction ledger intentionally locks its target on
        // attack. For an opt-in static scene sidecar we additionally need the
        // pre-attack intact state. In controlled episodes ScenarioRunner
        // already supplies that authoritative target, so expose it here only
        // as a version-0 capture fallback; normal tick records are unchanged.
        JsonObject sidecarTracked = tracked.deepCopy();
        long version = 0L;
        if (tracked.has("version")) {
            version = tracked.get("version").getAsLong();
        } else if (ScenarioRunner.enabled()) {
            BlockPos target = ScenarioRunner.TARGET;
            String currentId = blockId(client, target);
            sidecarTracked.addProperty("sidecar_authority",
                    "controlled_target_preinteraction_fallback");
            sidecarTracked.addProperty("object_id", client.level.dimension().identifier()
                    + ":" + target.getX() + "," + target.getY() + "," + target.getZ());
            sidecarTracked.add("block_pos", integerVec3(target.getX(), target.getY(), target.getZ()));
            sidecarTracked.addProperty("block_id", currentId);
            sidecarTracked.addProperty("present", !"minecraft:air".equals(currentId));
            sidecarTracked.addProperty("version", version);
        } else {
            return;
        }
        boolean scheduledAnchor = sceneVoxelAnchorTicks.contains(tickIndex);
        if (version == lastSceneVoxelVersion && !scheduledAnchor) {
            return;
        }
        BlockPos playerBlock = client.player.blockPosition();
        BlockPos origin = playerBlock.offset(-sceneVoxelRadiusXZ, -sceneVoxelHalfHeight,
                -sceneVoxelRadiusXZ);
        int width = sceneVoxelRadiusXZ * 2 + 1;
        int height = sceneVoxelHalfHeight * 2 + 1;
        Map<String, Integer> paletteIndex = new LinkedHashMap<>();
        List<String> blockIds = new ArrayList<>(width * width * height);
        JsonArray indices = new JsonArray();
        for (int y = 0; y < height; y++) {
            for (int z = 0; z < width; z++) {
                for (int x = 0; x < width; x++) {
                    String id = blockId(client, origin.offset(x, y, z));
                    blockIds.add(id);
                    indices.add(paletteIndex.computeIfAbsent(id, ignored -> paletteIndex.size()));
                }
            }
        }
        JsonObject snapshot = new JsonObject();
        snapshot.addProperty("schema_version", SCHEMA_VERSION);
        snapshot.addProperty("semantics", "post_tick_authoritative_static_scene_voxel_sidecar");
        snapshot.addProperty("captured_tick_index", tickIndex);
        snapshot.addProperty("capture_kind", scheduledAnchor
                ? "declared_stable_anchor" : "lifecycle_change");
        snapshot.addProperty("tracked_object_version", version);
        snapshot.add("origin_world_xyz", integerVec3(origin.getX(), origin.getY(), origin.getZ()));
        snapshot.add("shape_yzx", integerVec3(height, width, width));
        snapshot.addProperty("flatten_order", "y,z,x;x_fastest");
        JsonArray palette = new JsonArray();
        paletteIndex.keySet().forEach(palette::add);
        snapshot.add("palette", palette);
        snapshot.add("indices", indices);
        snapshot.addProperty("fingerprint_sha256", sha256(String.join("\n", blockIds)));
        snapshot.add("tracked_voxel", sidecarTracked);
        snapshot.add("camera", playerState(client));
        String filename = scheduledAnchor
                ? String.format(Locale.ROOT, "scene_voxels_v%03d_t%03d.json", version, tickIndex)
                : String.format(Locale.ROOT, "scene_voxels_v%03d.json", version);
        atomicWrite(directory.resolve(filename), GSON.toJson(snapshot) + "\n");
        if (!scheduledAnchor) {
            lastSceneVoxelVersion = version;
        }
    }

    private JsonObject trackedVoxel(Minecraft client, InputSnapshot input, JsonObject centerHit) {
        JsonArray events = new JsonArray();
        boolean attackRising = input.attack() && !previousAttack;
        if (trackedBlockPos == null && attackRising) {
            if (previousCenterBlockPos != null) {
                trackedBlockPos = previousCenterBlockPos.immutable();
                trackedBlockId = previousCenterBlockId;
            } else if ("block".equals(centerHit.get("type").getAsString())) {
                JsonArray pos = centerHit.getAsJsonArray("block_pos");
                trackedBlockPos = new BlockPos(pos.get(0).getAsInt(), pos.get(1).getAsInt(),
                        pos.get(2).getAsInt());
                trackedBlockId = centerHit.get("block_id").getAsString();
            }
        }

        JsonObject result = new JsonObject();
        result.addProperty("locked", trackedBlockPos != null);
        // State semantics v3 adds explicit placement intent while retaining
        // the v2 lifecycle fields. Legacy `version` remains unchanged.
        result.addProperty("state_semantics_version", 3);
        if (trackedBlockPos != null) {
            String currentId = blockId(client, trackedBlockPos);
            if (trackedBlockId != null && !trackedBlockId.equals(currentId)) {
                trackedBlockVersion++;
                JsonObject event = new JsonObject();
                event.addProperty("type", eventType(trackedBlockId, currentId));
                event.addProperty("from_block_id", trackedBlockId);
                event.addProperty("to_block_id", currentId);
                event.addProperty("version", trackedBlockVersion);
                events.add(event);
            }
            trackedBlockId = currentId;
            result.addProperty("object_id", client.level.dimension().identifier()
                    + ":" + trackedBlockPos.getX() + "," + trackedBlockPos.getY()
                    + "," + trackedBlockPos.getZ());
            result.add("block_pos", integerVec3(trackedBlockPos.getX(), trackedBlockPos.getY(),
                    trackedBlockPos.getZ()));
            result.addProperty("block_id", currentId);
            result.addProperty("present", !"minecraft:air".equals(currentId));
            result.addProperty("version", trackedBlockVersion);
        }
        // These are post-transition values.  A row with `block_destroyed`
        // or `block_placed` must never report the prior lifecycle version.
        boolean enginePhysicalPresent = trackedBlockPos != null
                && !"minecraft:air".equals(blockId(client, trackedBlockPos));
        result.addProperty("engine_physical_present", enginePhysicalPresent);
        result.addProperty("engine_transition_revision", trackedBlockVersion);
        result.addProperty("object_lifecycle_version", trackedBlockVersion);
        result.addProperty("interaction_transition_phase", input.attack()
                ? "attack_transition"
                : (input.use() ? "placement_transition"
                : (!enginePhysicalPresent ? "stable_destroyed"
                : (trackedBlockVersion == 0 ? "stable_intact" : "stable_placed"))));
        result.add("events", events);

        previousAttack = input.attack();
        if ("block".equals(centerHit.get("type").getAsString())) {
            JsonArray pos = centerHit.getAsJsonArray("block_pos");
            previousCenterBlockPos = new BlockPos(pos.get(0).getAsInt(), pos.get(1).getAsInt(),
                    pos.get(2).getAsInt());
            previousCenterBlockId = centerHit.get("block_id").getAsString();
        } else {
            previousCenterBlockPos = null;
            previousCenterBlockId = null;
        }
        return result;
    }

    private String eventType(String before, String after) {
        if (!"minecraft:air".equals(before) && "minecraft:air".equals(after)) {
            return "block_destroyed";
        }
        if ("minecraft:air".equals(before) && !"minecraft:air".equals(after)) {
            return "block_placed";
        }
        return "block_replaced";
    }

    private String blockId(Minecraft client, BlockPos pos) {
        return BuiltInRegistries.BLOCK.getKey(
                client.level.getBlockState(pos).getBlock()).toString();
    }

    private String sha256(String value) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(digest.digest(value.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 unavailable", impossible);
        }
    }

    public void recordFrame(Minecraft client, LevelRenderContext context) throws IOException {
        requireOpen();
        long recordedFrameIndex = frameIndex;
        JsonObject row = baseRow("frame", recordedFrameIndex, client);
        row.addProperty("latest_tick_index", tickIndex == 0 ? -1 : tickIndex - 1);
        row.addProperty("world_clock", client.level.getOverworldClockTime());
        row.add("camera", cameraState(context.gameRenderer().mainCamera()));
        row.add("viewport", viewport(client));
        writeLine(frameWriter, row);
        frameIndex++;
        if (frameIndex % 60 == 0) {
            frameWriter.flush();
        }
        maybeCaptureRgb(context, recordedFrameIndex);
        maybeCaptureDepth(context, recordedFrameIndex);
        maybeCaptureSurfaceRoi(context, recordedFrameIndex);
    }

    /** Opt-in, low-rate GPU depth readback aligned to the same rendered frame as RGB. */
    private void maybeCaptureDepth(LevelRenderContext context, long sourceFrameIndex) throws IOException {
        long tick = tickIndex - 1;
        if (!captureDepth || tick < depthIntervalTicks || tick % depthIntervalTicks != 0 || tick == lastDepthTick) return;
        lastDepthTick = tick;
        // macOS's current OpenGL backend rejects depth-attachment readback
        // (GL_INVALID_FRAMEBUFFER_OPERATION). Default to deterministic world
        // ray depth instead: it is a geometric supervision signal, not a
        // claim of direct GPU-buffer capture.
        if (!Boolean.getBoolean("oasis.recorder.depth_gpu_readback")) { captureRayDepth(context, sourceFrameIndex, tick); return; }
        if (depthCaptureInFlight) { JsonObject drop = new JsonObject(); drop.addProperty("kind", "depth_drop"); drop.addProperty("index", depthDropIndex++); drop.addProperty("latest_tick_index", tick); drop.addProperty("reason", "previous_gpu_readback_in_flight"); writeLine(depthDropWriter, drop); depthDropWriter.flush(); return; }
        GpuTexture texture = context.gameRenderer().mainRenderTarget().getDepthTexture();
        if (texture == null || !texture.getFormat().hasDepthAspect() || texture.getFormat().blockSize() != 4) throw new IOException("unsupported main depth texture");
        int width = texture.getWidth(0), height = texture.getHeight(0), factor = depthDownscale;
        int outWidth = (width + factor - 1) / factor, outHeight = (height + factor - 1) / factor;
        GpuBuffer buffer = RenderSystem.getDevice().createBuffer(() -> "oasis_depth_readback", GpuBuffer.USAGE_COPY_DST | GpuBuffer.USAGE_MAP_READ, (long) width * height * 4);
        depthCaptureInFlight = true; long capture = depthIndex;
        var encoder = RenderSystem.getDevice().createCommandEncoder();
        encoder.copyTextureToBuffer(texture, buffer, 0, () -> {
            Path relative = Path.of("depth", String.format(Locale.ROOT, "depth_%06d.f32", capture)); Path output = directory.resolve(relative); Path temp = output.resolveSibling("." + output.getFileName() + ".tmp");
            try (GpuBufferSlice.MappedView mapped = buffer.map(true, false)) {
                ByteBuffer raw = mapped.data().duplicate().order(ByteOrder.nativeOrder()); ByteBuffer packed = ByteBuffer.allocate(outWidth * outHeight * 4).order(ByteOrder.LITTLE_ENDIAN);
                for (int y = 0; y < outHeight; y++) for (int x = 0; x < outWidth; x++) { int sx = Math.min(width - 1, x * factor + factor / 2); int sy = height - 1 - Math.min(height - 1, y * factor + factor / 2); packed.putFloat(raw.getFloat((sy * width + sx) * 4)); }
                Files.write(temp, packed.array()); moveAtomically(temp, output);
                synchronized (this) { if (closed) { Files.deleteIfExists(output); return; } JsonObject row = new JsonObject(); row.addProperty("kind", "depth"); row.addProperty("index", capture); row.addProperty("source_frame_index", sourceFrameIndex); row.addProperty("latest_tick_index", tick); row.addProperty("path", relative.toString()); row.addProperty("width", outWidth); row.addProperty("height", outHeight); row.addProperty("encoding", "float32_le_depth_buffer_top_left"); writeLine(depthWriter, row); depthWriter.flush(); depthIndex++; }
            } catch (IOException | RuntimeException error) { asynchronousFailure = error instanceof IOException io ? io : new IOException("depth capture failed", error); try { Files.deleteIfExists(temp); } catch (IOException ignored) {} } finally { buffer.close(); depthCaptureInFlight = false; }
        }, 0);
        encoder.submit();
    }

    private void captureRayDepth(LevelRenderContext context, long sourceFrameIndex, long tick) throws IOException {
        Minecraft client = Minecraft.getInstance(); int width = client.getWindow().getWidth(), height = client.getWindow().getHeight(), factor = depthDownscale;
        int outWidth = (width + factor - 1) / factor, outHeight = (height + factor - 1) / factor; ByteBuffer packed = ByteBuffer.allocate(outWidth * outHeight * 4).order(ByteOrder.LITTLE_ENDIAN);
        double yaw = Math.toRadians(client.player.getYRot()), pitch = Math.toRadians(client.player.getXRot()); Vec3 eye = client.player.getEyePosition();
        Vec3 forward = new Vec3(-Math.sin(yaw) * Math.cos(pitch), -Math.sin(pitch), Math.cos(yaw) * Math.cos(pitch)); Vec3 right = new Vec3(Math.cos(yaw), 0, Math.sin(yaw)); Vec3 up = forward.cross(right).normalize();
        double tanV = Math.tan(Math.toRadians(context.gameRenderer().mainCamera().getFov()) / 2.0), tanH = tanV * width / (double) height;
        for (int y = 0; y < outHeight; y++) for (int x = 0; x < outWidth; x++) { double u = x * factor + factor * 0.5, v = y * factor + factor * 0.5; Vec3 dir = forward.add(right.scale(-(u - width * .5) / (width * .5) * tanH)).add(up.scale(-(v - height * .5) / (height * .5) * tanV)).normalize(); HitResult hit = client.level.clip(new ClipContext(eye, eye.add(dir.scale(64.0)), ClipContext.Block.COLLIDER, ClipContext.Fluid.NONE, client.player)); packed.putFloat((float) Math.min(1.0, eye.distanceTo(hit.getLocation()) / 64.0)); }
        long capture = depthIndex; Path relative = Path.of("depth", String.format(Locale.ROOT, "depth_%06d.f32", capture)); Path output = directory.resolve(relative); Path temp = output.resolveSibling("." + output.getFileName() + ".tmp"); Files.write(temp, packed.array()); moveAtomically(temp, output);
        JsonObject row = new JsonObject(); row.addProperty("kind", "ray_depth"); row.addProperty("index", capture); row.addProperty("source_frame_index", sourceFrameIndex); row.addProperty("latest_tick_index", tick); row.addProperty("path", relative.toString()); row.addProperty("width", outWidth); row.addProperty("height", outHeight); row.addProperty("encoding", "float32_le_linear_ray_distance_over_64m_top_left"); writeLine(depthWriter, row); depthWriter.flush(); depthIndex++;
    }

    /**
     * H6-1: collect exact world-surface labels only for rays passing through
     * the current projection of the authoritative target cube.  Unlike H5
     * ray-depth this is neither full-frame nor a GPU depth-buffer claim.
     */
    private void maybeCaptureSurfaceRoi(
            LevelRenderContext context, long sourceFrameIndex) throws IOException {
        long tick = tickIndex - 1;
        if (!captureSurfaceRoi || tick < surfaceRoiPhaseTicks
                || Math.floorMod(tick - surfaceRoiPhaseTicks, surfaceRoiIntervalTicks) != 0
                || tick == lastSurfaceRoiTick) {
            return;
        }
        if (latestTrackedVoxelForFrame == null) {
            throw new IOException("surface ROI capture has no authoritative tick snapshot");
        }
        lastSurfaceRoiTick = tick;
        captureSurfaceRoi(context, sourceFrameIndex, tick);
    }

    private void captureSurfaceRoi(
            LevelRenderContext context, long sourceFrameIndex, long tick) throws IOException {
        long startedNs = System.nanoTime();
        Minecraft client = Minecraft.getInstance();
        Camera camera = context.gameRenderer().mainCamera();
        int framebufferWidth = client.getWindow().getWidth();
        int framebufferHeight = client.getWindow().getHeight();
        int rgbWidth = (framebufferWidth + rgbDownscale - 1) / rgbDownscale;
        int rgbHeight = (framebufferHeight + rgbDownscale - 1) / rgbDownscale;
        Vec3 eye = camera.position();
        double yaw = Math.toRadians(camera.yRot());
        double pitch = Math.toRadians(camera.xRot());
        Vec3 forward = new Vec3(
                -Math.sin(yaw) * Math.cos(pitch), -Math.sin(pitch),
                Math.cos(yaw) * Math.cos(pitch));
        Vec3 right = new Vec3(Math.cos(yaw), 0.0, Math.sin(yaw));
        Vec3 up = forward.cross(right).normalize();
        double tanV = Math.tan(Math.toRadians(camera.getFov()) / 2.0);
        double tanH = tanV * framebufferWidth / (double) framebufferHeight;
        BlockPos target = ScenarioRunner.TARGET;
        ProjectedTargetRoi roi = projectTargetRoi(
                target, eye, forward, right, up, tanH, tanV,
                framebufferWidth, framebufferHeight);

        JsonObject row = new JsonObject();
        row.addProperty("schema_version", SCHEMA_VERSION);
        row.addProperty("kind", "surface_roi_raycast");
        row.addProperty("index", surfaceRoiIndex++);
        row.addProperty("source_frame_index", sourceFrameIndex);
        row.addProperty("latest_tick_index", tick);
        row.addProperty("coordinate_system", "framebuffer_px_top_left");
        row.addProperty("rgb_downscale_factor", rgbDownscale);
        row.addProperty("rgb_width", rgbWidth);
        row.addProperty("rgb_height", rgbHeight);
        row.addProperty("max_distance_m", 64.0);
        // H7 consumes only calibration-session world points. Persist the
        // render camera that generated them so a later non-recursive world
        // reprojection does not infer pose from player state or future RGB.
        row.add("camera", cameraState(camera));
        row.add("target_block_pos", integerVec3(target.getX(), target.getY(), target.getZ()));
        row.addProperty("target_in_front", roi.targetInFront());
        row.addProperty("roi_intersects_viewport", roi.intersectsViewport());
        row.add("roi_bbox_framebuffer_px_top_left", integerVec4(
                roi.minX(), roi.minY(), roi.maxXExclusive(), roi.maxYExclusive()));
        if (roi.targetInFront()) {
            row.add("target_projected_bounds_framebuffer_px", doubleVec4(
                    roi.unclippedMinX(), roi.unclippedMinY(),
                    roi.unclippedMaxX(), roi.unclippedMaxY()));
        } else {
            row.add("target_projected_bounds_framebuffer_px", JsonNull.INSTANCE);
        }
        JsonObject state = new JsonObject();
        for (String field : List.of("engine_physical_present", "engine_transition_revision",
                "object_lifecycle_version", "interaction_transition_phase")) {
            if (!latestTrackedVoxelForFrame.has(field)) {
                throw new IOException("surface ROI capture missing state semantics: " + field);
            }
            state.add(field, latestTrackedVoxelForFrame.get(field));
        }
        row.add("state", state);

        int roiWidth = Math.max(0, roi.maxXExclusive() - roi.minX());
        int roiHeight = Math.max(0, roi.maxYExclusive() - roi.minY());
        int strideX = Math.max(surfaceRoiMinimumStride,
                ceilDiv(roiWidth, surfaceRoiMaximumGridSide));
        int strideY = Math.max(surfaceRoiMinimumStride,
                ceilDiv(roiHeight, surfaceRoiMaximumGridSide));
        int columns = roiWidth == 0 ? 0 : ceilDiv(roiWidth, strideX);
        int rows = roiHeight == 0 ? 0 : ceilDiv(roiHeight, strideY);
        row.add("sample_stride_xy_framebuffer_px", integerVec2(strideX, strideY));
        row.add("grid_shape_yx", integerVec2(rows, columns));

        Map<String, Integer> blockPalette = new LinkedHashMap<>();
        blockPalette.put("minecraft:air", 0);
        Map<String, Integer> facePalette = new LinkedHashMap<>();
        facePalette.put("none", 0);
        JsonArray samples = new JsonArray();
        int targetCubeSupportCount = 0;
        for (int rowIndex = 0; rowIndex < rows; rowIndex++) {
            int pixelY = Math.min(roi.maxYExclusive() - 1,
                    roi.minY() + rowIndex * strideY + strideY / 2);
            for (int columnIndex = 0; columnIndex < columns; columnIndex++) {
                int pixelX = Math.min(roi.maxXExclusive() - 1,
                        roi.minX() + columnIndex * strideX + strideX / 2);
                Vec3 direction = framebufferRayDirection(pixelX + 0.5, pixelY + 0.5,
                        framebufferWidth, framebufferHeight, forward, right, up, tanH, tanV);
                boolean targetCubeSupport = rayIntersectsTargetCube(eye, direction, target, 64.0);
                targetCubeSupportCount += targetCubeSupport ? 1 : 0;
                HitResult hit = client.level.clip(new ClipContext(eye,
                        eye.add(direction.scale(64.0)), ClipContext.Block.COLLIDER,
                        ClipContext.Fluid.NONE, client.player));
                boolean hitValid = hit.getType() == HitResult.Type.BLOCK
                        && hit instanceof BlockHitResult;
                JsonObject sample = new JsonObject();
                sample.addProperty("x_framebuffer_px", pixelX);
                sample.addProperty("y_framebuffer_px", pixelY);
                sample.addProperty("target_cube_support", targetCubeSupport);
                sample.addProperty("hit_valid", hitValid);
                sample.addProperty("hit_distance_m", Math.min(64.0,
                        eye.distanceTo(hit.getLocation())));
                if (hitValid) {
                    BlockHitResult blockHit = (BlockHitResult) hit;
                    BlockPos blockPos = blockHit.getBlockPos();
                    String blockId = blockId(client, blockPos);
                    int blockIdIndex = paletteIndex(blockPalette, blockId);
                    int faceIndex = paletteIndex(facePalette,
                            blockHit.getDirection().getName());
                    sample.addProperty("hit_block_id", blockIdIndex);
                    sample.add("hit_block_xyz", integerVec3(blockPos.getX(), blockPos.getY(),
                            blockPos.getZ()));
                    sample.add("hit_world_xyz", vec3(hit.getLocation()));
                    sample.addProperty("hit_face", faceIndex);
                } else {
                    sample.addProperty("hit_block_id", 0);
                    // Gson intentionally omits JsonNull fields by default.
                    // Empty arrays preserve a stable per-sample schema while
                    // hit_valid=false makes their non-coordinate meaning explicit.
                    sample.add("hit_block_xyz", new JsonArray());
                    sample.add("hit_world_xyz", new JsonArray());
                    sample.addProperty("hit_face", 0);
                }
                samples.add(sample);
            }
        }
        row.addProperty("sample_count", samples.size());
        row.addProperty("target_cube_support_count", targetCubeSupportCount);
        row.add("samples", samples);
        JsonArray blockIds = new JsonArray();
        blockPalette.keySet().forEach(blockIds::add);
        row.add("hit_block_id_palette", blockIds);
        JsonArray faces = new JsonArray();
        facePalette.keySet().forEach(faces::add);
        row.add("hit_face_palette", faces);
        row.addProperty("capture_duration_ns", System.nanoTime() - startedNs);
        writeLine(surfaceRoiWriter, row);
        surfaceRoiWriter.flush();
    }

    private ProjectedTargetRoi projectTargetRoi(
            BlockPos target, Vec3 eye, Vec3 forward, Vec3 right, Vec3 up,
            double tanH, double tanV, int width, int height) {
        double minX = Double.POSITIVE_INFINITY;
        double minY = Double.POSITIVE_INFINITY;
        double maxX = Double.NEGATIVE_INFINITY;
        double maxY = Double.NEGATIVE_INFINITY;
        boolean allCornersInFront = true;
        for (int dx = 0; dx <= 1; dx++) {
            for (int dy = 0; dy <= 1; dy++) {
                for (int dz = 0; dz <= 1; dz++) {
                    Vec3 delta = new Vec3(target.getX() + dx - eye.x,
                            target.getY() + dy - eye.y, target.getZ() + dz - eye.z);
                    double depth = delta.dot(forward);
                    if (depth <= 1.0e-4) {
                        allCornersInFront = false;
                        continue;
                    }
                    double projectedX = width * 0.5 - delta.dot(right) / depth / tanH * width * 0.5;
                    double projectedY = height * 0.5 - delta.dot(up) / depth / tanV * height * 0.5;
                    minX = Math.min(minX, projectedX);
                    minY = Math.min(minY, projectedY);
                    maxX = Math.max(maxX, projectedX);
                    maxY = Math.max(maxY, projectedY);
                }
            }
        }
        if (!allCornersInFront || !Double.isFinite(minX) || !Double.isFinite(minY)) {
            return ProjectedTargetRoi.notInFront();
        }
        int clippedMinX = clamp((int) Math.floor(minX), 0, width);
        int clippedMinY = clamp((int) Math.floor(minY), 0, height);
        int clippedMaxX = clamp((int) Math.ceil(maxX), 0, width);
        int clippedMaxY = clamp((int) Math.ceil(maxY), 0, height);
        return new ProjectedTargetRoi(true,
                clippedMaxX > clippedMinX && clippedMaxY > clippedMinY,
                clippedMinX, clippedMinY, clippedMaxX, clippedMaxY,
                minX, minY, maxX, maxY);
    }

    private Vec3 framebufferRayDirection(double x, double y, int width, int height,
            Vec3 forward, Vec3 right, Vec3 up, double tanH, double tanV) {
        return forward.add(right.scale(-(x - width * 0.5) / (width * 0.5) * tanH))
                .add(up.scale(-(y - height * 0.5) / (height * 0.5) * tanV)).normalize();
    }

    private boolean rayIntersectsTargetCube(
            Vec3 origin, Vec3 direction, BlockPos target, double maximumDistance) {
        double near = 0.0;
        double far = maximumDistance;
        double[] originValues = {origin.x, origin.y, origin.z};
        double[] directionValues = {direction.x, direction.y, direction.z};
        double[] minimum = {target.getX(), target.getY(), target.getZ()};
        double[] maximum = {target.getX() + 1.0, target.getY() + 1.0, target.getZ() + 1.0};
        for (int axis = 0; axis < 3; axis++) {
            if (Math.abs(directionValues[axis]) < 1.0e-12) {
                if (originValues[axis] < minimum[axis] || originValues[axis] > maximum[axis]) {
                    return false;
                }
                continue;
            }
            double first = (minimum[axis] - originValues[axis]) / directionValues[axis];
            double second = (maximum[axis] - originValues[axis]) / directionValues[axis];
            if (first > second) {
                double temporary = first;
                first = second;
                second = temporary;
            }
            near = Math.max(near, first);
            far = Math.min(far, second);
            if (far < near) {
                return false;
            }
        }
        return far >= 0.0 && near <= maximumDistance;
    }

    private int paletteIndex(Map<String, Integer> palette, String value) {
        Integer existing = palette.get(value);
        if (existing != null) {
            return existing;
        }
        int index = palette.size();
        palette.put(value, index);
        return index;
    }

    private int ceilDiv(int numerator, int denominator) {
        return (numerator + denominator - 1) / denominator;
    }

    private int clamp(int value, int lower, int upper) {
        return Math.max(lower, Math.min(upper, value));
    }

    private record ProjectedTargetRoi(
            boolean targetInFront, boolean intersectsViewport,
            int minX, int minY, int maxXExclusive, int maxYExclusive,
            double unclippedMinX, double unclippedMinY,
            double unclippedMaxX, double unclippedMaxY) {
        private static ProjectedTargetRoi notInFront() {
            return new ProjectedTargetRoi(false, false, 0, 0, 0, 0,
                    0.0, 0.0, 0.0, 0.0);
        }
    }

    private void maybeCaptureRgb(LevelRenderContext context, long sourceFrameIndex) throws IOException {
        long latestTickIndex = tickIndex - 1;
        // The first rendered frame after opening a session can contain an
        // incompletely populated main target on macOS. Defer one RGB interval
        // beyond the metadata warm-up so no partially black bootstrap frame is
        // admitted to the dataset.
        if (!captureRgb || latestTickIndex < rgbIntervalTicks
                || latestTickIndex % rgbIntervalTicks != 0
                || latestTickIndex == lastRgbTick) {
            return;
        }
        lastRgbTick = latestTickIndex;
        if (rgbCaptureInFlight) {
            JsonObject drop = new JsonObject();
            drop.addProperty("schema_version", SCHEMA_VERSION);
            drop.addProperty("kind", "rgb_drop");
            drop.addProperty("index", rgbDropIndex++);
            drop.addProperty("source_frame_index", sourceFrameIndex);
            drop.addProperty("latest_tick_index", latestTickIndex);
            drop.addProperty("monotonic_time_ns", System.nanoTime());
            drop.addProperty("wall_time_utc", Instant.now().toString());
            drop.addProperty("reason", "previous_gpu_readback_in_flight");
            writeLine(rgbDropWriter, drop);
            rgbDropWriter.flush();
            return;
        }
        rgbCaptureInFlight = true;
        long captureIndex = rgbIndex;
        long requestedAt = System.nanoTime();
        Screenshot.takeScreenshot(context.gameRenderer().mainRenderTarget(), rgbDownscale, image -> {
            Path relativePath = Path.of("rgb", String.format(Locale.ROOT,
                    "rgb_%06d.png", captureIndex));
            Path outputPath = directory.resolve(relativePath);
            Path temporaryPath = outputPath.resolveSibling("." + outputPath.getFileName() + ".tmp.png");
            try {
                image.writeToFile(temporaryPath);
                moveAtomically(temporaryPath, outputPath);
                synchronized (this) {
                    if (closed) {
                        Files.deleteIfExists(outputPath);
                        return;
                    }
                    JsonObject row = new JsonObject();
                    row.addProperty("schema_version", SCHEMA_VERSION);
                    row.addProperty("kind", "rgb");
                    row.addProperty("index", captureIndex);
                    row.addProperty("source_frame_index", sourceFrameIndex);
                    row.addProperty("latest_tick_index", latestTickIndex);
                    row.addProperty("requested_monotonic_time_ns", requestedAt);
                    row.addProperty("completed_monotonic_time_ns", System.nanoTime());
                    row.addProperty("wall_time_utc", Instant.now().toString());
                    row.addProperty("path", relativePath.toString());
                    row.addProperty("width", image.getWidth());
                    row.addProperty("height", image.getHeight());
                    row.addProperty("downscale_factor", rgbDownscale);
                    writeLine(rgbWriter, row);
                    rgbWriter.flush();
                    rgbIndex++;
                }
            } catch (IOException | RuntimeException error) {
                asynchronousFailure = error instanceof IOException ioError
                        ? ioError : new IOException("RGB capture failed", error);
                try {
                    Files.deleteIfExists(temporaryPath);
                } catch (IOException cleanupError) {
                    asynchronousFailure.addSuppressed(cleanupError);
                }
            } finally {
                image.close();
                rgbCaptureInFlight = false;
            }
        });
    }

    private JsonObject baseRow(String kind, long index, Minecraft client) {
        JsonObject row = new JsonObject();
        row.addProperty("schema_version", SCHEMA_VERSION);
        row.addProperty("kind", kind);
        row.addProperty("index", index);
        row.addProperty("monotonic_time_ns", System.nanoTime());
        row.addProperty("wall_time_utc", Instant.now().toString());
        row.addProperty("paused", client.isPaused());
        return row;
    }

    private JsonObject playerState(Minecraft client) {
        JsonObject player = new JsonObject();
        player.add("position", vec3(client.player.position()));
        player.add("eye_position", vec3(client.player.getEyePosition()));
        player.addProperty("yaw_deg", client.player.getYRot());
        player.addProperty("pitch_deg", client.player.getXRot());
        return player;
    }

    private JsonObject cameraState(Camera camera) {
        JsonObject result = new JsonObject();
        result.add("position", vec3(camera.position()));
        result.addProperty("yaw_deg", camera.yRot());
        result.addProperty("pitch_deg", camera.xRot());
        result.addProperty("vertical_fov_deg", camera.getFov());
        Quaternionf q = camera.rotation();
        JsonArray quaternion = new JsonArray();
        quaternion.add(q.x);
        quaternion.add(q.y);
        quaternion.add(q.z);
        quaternion.add(q.w);
        result.add("quaternion_xyzw", quaternion);
        return result;
    }

    private JsonObject centerHit(Minecraft client) {
        JsonObject result = new JsonObject();
        HitResult hit = client.hitResult;
        if (hit == null) {
            result.addProperty("type", "none");
            return result;
        }
        result.addProperty("type", hit.getType().name().toLowerCase(Locale.ROOT));
        result.add("location", vec3(hit.getLocation()));
        result.addProperty("eye_distance", client.player.getEyePosition().distanceTo(hit.getLocation()));
        if (hit.getType() == HitResult.Type.BLOCK && hit instanceof BlockHitResult blockHit) {
            BlockPos pos = blockHit.getBlockPos();
            result.add("block_pos", integerVec3(pos.getX(), pos.getY(), pos.getZ()));
            result.addProperty("face", blockHit.getDirection().getName());
            result.addProperty("block_id", BuiltInRegistries.BLOCK.getKey(
                    client.level.getBlockState(pos).getBlock()).toString());
        }
        return result;
    }

    private JsonObject viewport(Minecraft client) {
        JsonObject result = new JsonObject();
        result.addProperty("framebuffer_width", client.getWindow().getWidth());
        result.addProperty("framebuffer_height", client.getWindow().getHeight());
        result.addProperty("screen_width", client.getWindow().getScreenWidth());
        result.addProperty("screen_height", client.getWindow().getScreenHeight());
        return result;
    }

    private JsonArray vec3(Vec3 value) {
        JsonArray result = new JsonArray();
        result.add(value.x);
        result.add(value.y);
        result.add(value.z);
        return result;
    }

    private JsonArray integerVec3(int x, int y, int z) {
        JsonArray result = new JsonArray();
        result.add(x);
        result.add(y);
        result.add(z);
        return result;
    }

    private List<Long> nonNegativeTickListProperty(String name) {
        String raw = System.getProperty(name, "").trim();
        if (raw.isEmpty()) {
            return List.of();
        }
        Set<Long> values = new LinkedHashSet<>();
        for (String part : raw.split(",")) {
            String token = part.trim();
            if (token.isEmpty()) {
                throw new IllegalArgumentException(name + " contains an empty tick");
            }
            long tick;
            try {
                tick = Long.parseLong(token);
            } catch (NumberFormatException error) {
                throw new IllegalArgumentException(name + " must contain integer ticks", error);
            }
            if (tick < 0 || !values.add(tick)) {
                throw new IllegalArgumentException(
                        name + " must contain unique nonnegative ticks");
            }
        }
        return List.copyOf(values);
    }

    private JsonArray integerVec2(int x, int y) {
        JsonArray result = new JsonArray();
        result.add(x);
        result.add(y);
        return result;
    }

    private JsonArray integerVec4(int x0, int y0, int x1, int y1) {
        JsonArray result = new JsonArray();
        result.add(x0);
        result.add(y0);
        result.add(x1);
        result.add(y1);
        return result;
    }

    private JsonArray doubleVec4(double x0, double y0, double x1, double y1) {
        JsonArray result = new JsonArray();
        result.add(x0);
        result.add(y0);
        result.add(x1);
        result.add(y1);
        return result;
    }

    private void writeLine(BufferedWriter writer, JsonObject value) throws IOException {
        writer.write(GSON.toJson(value));
        writer.newLine();
    }

    private void writeManifest(Minecraft client, boolean complete) throws IOException {
        JsonObject manifest = new JsonObject();
        manifest.addProperty("schema_version", SCHEMA_VERSION);
        manifest.addProperty("complete", complete);
        manifest.addProperty("started_at_utc", startedAt.toString());
        if (complete) {
            manifest.addProperty("completed_at_utc", Instant.now().toString());
        }
        manifest.addProperty("minecraft_version", modVersion("minecraft"));
        manifest.addProperty("fabric_loader_version", modVersion("fabricloader"));
        manifest.addProperty("fabric_api_version", modVersion("fabric-api"));
        manifest.addProperty("recorder_version", modVersion("oasis_recorder"));
        manifest.addProperty("session_namespace",
                System.getProperty("oasis.recorder.session_namespace", ""));
        manifest.addProperty("controlled_scenario", ScenarioRunner.SCENARIO);
        manifest.addProperty("controlled_scenario_variant", ScenarioRunner.VARIANT);
        manifest.addProperty("controlled_protocol", ScenarioRunner.PROTOCOL);
        manifest.addProperty("controlled_capture_role", ScenarioRunner.captureRole());
        manifest.addProperty("controlled_trajectory_direction",
                ScenarioRunner.TRAJECTORY_DIRECTION);
        manifest.addProperty("controlled_layout_class", ScenarioRunner.LAYOUT_CLASS);
        manifest.addProperty("controlled_target_lateral_offset_m",
                ScenarioRunner.TARGET_LATERAL_OFFSET_M);
        if (ScenarioRunner.enabled()) {
            manifest.addProperty("controlled_group_id", ScenarioRunner.GROUP_ID);
            manifest.addProperty("controlled_arena_variant", ScenarioRunner.ARENA_VARIANT);
            if (ScenarioRunner.LAYOUT_VARIANT >= 0) {
                manifest.addProperty("controlled_layout_variant", ScenarioRunner.LAYOUT_VARIANT);
                manifest.addProperty("controlled_scene_id", ScenarioRunner.SCENE_ID);
                manifest.addProperty("controlled_scene_seed", ScenarioRunner.SCENE_SEED);
                manifest.addProperty("controlled_blueprint_sha256",
                        ScenarioRunner.BLUEPRINT_SHA256);
                manifest.addProperty("controlled_scene_contract_sha256",
                        ScenarioRunner.SCENE_CONTRACT_SHA256);
                manifest.addProperty("controlled_target_eye_distance",
                        ScenarioRunner.TARGET_EYE_DISTANCE);
                manifest.addProperty("controlled_initial_scene_fingerprint_sha256",
                        ScenarioRunner.arenaFingerprintSha256());
                manifest.addProperty("controlled_arena_context_fingerprint_sha256",
                        ScenarioRunner.arenaContextFingerprintSha256());
            }
            manifest.addProperty("controlled_target_block_id", ScenarioRunner.TARGET_BLOCK_ID);
            manifest.addProperty("controlled_revisit_yaw_offset_deg",
                    ScenarioRunner.REVISIT_YAW_OFFSET_DEG);
            manifest.addProperty("controlled_revisit_pitch_offset_deg",
                    ScenarioRunner.REVISIT_PITCH_OFFSET_DEG);
            manifest.add("controlled_target_block_pos", integerVec3(
                    ScenarioRunner.TARGET.getX(), ScenarioRunner.TARGET.getY(),
                    ScenarioRunner.TARGET.getZ()));
        }
        manifest.addProperty("controller_action_camera_degrees_per_unit", 40.0F);
        manifest.addProperty("controller_action_camera_order",
                "index_15=cameraX_pitch,index_16=cameraY_yaw");
        manifest.addProperty("capture_enabled_property", true);
        manifest.addProperty("scene_voxel_sidecar_enabled", captureSceneVoxels);
        if (captureSceneVoxels) {
            manifest.addProperty("scene_voxel_radius_xz", sceneVoxelRadiusXZ);
            manifest.addProperty("scene_voxel_half_height", sceneVoxelHalfHeight);
            manifest.addProperty("scene_voxel_capture_policy",
                    "after_warmup_and_each_tracked_object_version");
        }
        manifest.addProperty("tick_records", tickIndex);
        manifest.addProperty("frame_records", frameIndex);
        manifest.addProperty("rgb_records", rgbIndex);
        manifest.addProperty("rgb_drop_records", rgbDropIndex);
        manifest.addProperty("rgb_capture_enabled", captureRgb);
        if (captureRgb) {
            manifest.addProperty("rgb_interval_ticks", rgbIntervalTicks);
            manifest.addProperty("rgb_downscale_factor", rgbDownscale);
        }
        manifest.addProperty("depth_capture_enabled", captureDepth);
        manifest.addProperty("depth_records", depthIndex);
        manifest.addProperty("depth_drop_records", depthDropIndex);
        if (captureDepth) { manifest.addProperty("depth_interval_ticks", depthIntervalTicks); manifest.addProperty("depth_downscale_factor", depthDownscale); }
        manifest.addProperty("surface_roi_capture_enabled", captureSurfaceRoi);
        manifest.addProperty("surface_roi_records", surfaceRoiIndex);
        if (captureSurfaceRoi) {
            manifest.addProperty("surface_roi_interval_ticks", surfaceRoiIntervalTicks);
            manifest.addProperty("surface_roi_phase_ticks", surfaceRoiPhaseTicks);
            manifest.addProperty("surface_roi_minimum_stride", surfaceRoiMinimumStride);
            manifest.addProperty("surface_roi_maximum_grid_side", surfaceRoiMaximumGridSide);
            manifest.addProperty("surface_roi_coordinate_system", "framebuffer_px_top_left");
            manifest.addProperty("surface_roi_semantics",
                    "CPU world raycasts through projected authoritative target cube; not GPU depth");
        }
        manifest.addProperty("fov_option_deg", client.options.fov().get());
        manifest.addProperty("render_distance_chunks", client.options.renderDistance().get());
        manifest.addProperty("simulation_distance_chunks", client.options.simulationDistance().get());
        manifest.add("viewport_at_start", viewport(client));
        JsonArray fields = new JsonArray();
        List.of("client_tick", "render_frame_metadata", "player_pose", "camera_pose",
                "center_raycast", "viewport").forEach(fields::add);
        if (captureRgb) {
            fields.add("rgb_candidate");
        }
        if (captureDepth) fields.add("depth_buffer_candidate");
        if (captureSurfaceRoi) fields.add("surface_roi_raycast_labels");
        fields.add("start_tick_input_state");
        fields.add("derived_action_25d");
        fields.add("camera_command");
        fields.add("controller_action_25d");
        fields.add("local_voxel_snapshot_5x7x7");
        if (captureSceneVoxels) {
            fields.add("scene_voxel_sidecar_bounded_static_map");
        }
        fields.add("tracked_voxel_memory");
        manifest.add("captured_fields", fields);
        JsonArray notYetCaptured = new JsonArray();
        List.of("semantic_mask", "instance_mask", "raw_input", "action_25d")
                .forEach(notYetCaptured::add);
        if (!captureRgb) {
            notYetCaptured.add("rgb");
        }
        manifest.add("not_yet_captured", notYetCaptured);
        JsonArray privacy = new JsonArray();
        List.of("launcher_accounts", "access_tokens", "player_name", "player_uuid", "chat",
                "multiplayer_server").forEach(privacy::add);
        manifest.add("explicitly_excluded", privacy);
        atomicWrite(manifestPath, GSON.toJson(manifest) + "\n");
    }

    private String modVersion(String id) {
        return FabricLoader.getInstance().getModContainer(id)
                .map(container -> container.getMetadata().getVersion().getFriendlyString())
                .orElse("unknown");
    }

    private void atomicWrite(Path target, String value) throws IOException {
        Path temporary = target.resolveSibling("." + target.getFileName() + ".tmp");
        Files.writeString(temporary, value, StandardCharsets.UTF_8);
        try {
            moveAtomically(temporary, target);
        } catch (IOException error) {
            Files.deleteIfExists(temporary);
            throw error;
        }
    }

    private void moveAtomically(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING,
                    StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException ignored) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private int positiveIntegerProperty(String name, int defaultValue) {
        int value = Integer.getInteger(name, defaultValue);
        if (value <= 0) {
            throw new IllegalArgumentException(name + " must be positive");
        }
        return value;
    }

    private int boundedPositiveIntegerProperty(String name, int defaultValue, int maximum) {
        int value = positiveIntegerProperty(name, defaultValue);
        if (value > maximum) {
            throw new IllegalArgumentException(name + " must be <= " + maximum);
        }
        return value;
    }

    private int boundedNonNegativeIntegerProperty(String name, int defaultValue, int maximum) {
        int value = Integer.getInteger(name, defaultValue);
        if (value < 0 || value > maximum) {
            throw new IllegalArgumentException(name + " must be in [0, " + maximum + "]");
        }
        return value;
    }

    private void requireOpen() {
        if (asynchronousFailure != null) {
            throw new IllegalStateException("asynchronous recorder write failed",
                    asynchronousFailure);
        }
        if (closed) {
            throw new IllegalStateException("recorder session is closed");
        }
    }

    @Override
    public void close() throws IOException {
        if (closed) {
            return;
        }
        closed = true;
        IOException failure = null;
        try {
            tickWriter.flush();
            tickWriter.close();
        } catch (IOException error) {
            failure = error;
        }
        try {
            frameWriter.flush();
            frameWriter.close();
        } catch (IOException error) {
            if (failure == null) {
                failure = error;
            } else {
                failure.addSuppressed(error);
            }
        }
        if (rgbWriter != null) {
            try {
                rgbWriter.flush();
                rgbWriter.close();
            } catch (IOException error) {
                if (failure == null) {
                    failure = error;
                } else {
                    failure.addSuppressed(error);
                }
            }
        }
        if (rgbDropWriter != null) {
            try {
                rgbDropWriter.flush();
                rgbDropWriter.close();
            } catch (IOException error) {
                if (failure == null) {
                    failure = error;
                } else {
                    failure.addSuppressed(error);
                }
            }
        }
        if (depthWriter != null) { try { depthWriter.flush(); depthWriter.close(); } catch (IOException error) { if (failure == null) failure = error; else failure.addSuppressed(error); } }
        if (depthDropWriter != null) { try { depthDropWriter.flush(); depthDropWriter.close(); } catch (IOException error) { if (failure == null) failure = error; else failure.addSuppressed(error); } }
        if (surfaceRoiWriter != null) { try { surfaceRoiWriter.flush(); surfaceRoiWriter.close(); } catch (IOException error) { if (failure == null) failure = error; else failure.addSuppressed(error); } }
        try {
            // Minecraft is still available during normal disconnect/shutdown.
            writeManifest(Minecraft.getInstance(), true);
        } catch (IOException | RuntimeException error) {
            if (failure == null && error instanceof IOException ioError) {
                failure = ioError;
            } else if (failure != null) {
                failure.addSuppressed(error);
            } else {
                throw error;
            }
        }
        if (failure != null) {
            throw failure;
        }
    }
}
