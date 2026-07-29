package ai.openoasis.recorder;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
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
import net.minecraft.util.Mth;
import org.joml.Quaternionf;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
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
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Minimal Stage-2 metadata recorder.
 *
 * <p>This class intentionally does not capture RGB yet.  It first proves that
 * client ticks, rendered frames, camera pose and center raycast can be recorded
 * with explicit counters and fail-closed I/O semantics.  RGB/depth/masks are
 * added only after this metadata alignment is validated in a live run.</p>
 */
public final class RecorderSession implements AutoCloseable {
    public static final int SCHEMA_VERSION = 1;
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
    private final Path rgbDirectory;
    private final boolean captureRgb;
    private final int rgbIntervalTicks;
    private final int rgbDownscale;
    private final Instant startedAt;
    private long tickIndex;
    private long frameIndex;
    private long rgbIndex;
    private long rgbDropIndex;
    private long lastRgbTick = -1;
    private boolean rgbCaptureInFlight;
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
        row.add("local_voxels", localVoxels(client));
        row.add("tracked_voxel", trackedVoxel(client, input, centerHit));
        writeLine(tickWriter, row);
        tickIndex++;
        if (tickIndex % 20 == 0) {
            tickWriter.flush();
        }
    }

    private JsonObject inputState(InputSnapshot input, Minecraft client) {
        JsonObject result = new JsonObject();
        result.addProperty("semantics", "sampled_at_start_client_tick");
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
        manifest.addProperty("capture_enabled_property", true);
        manifest.addProperty("tick_records", tickIndex);
        manifest.addProperty("frame_records", frameIndex);
        manifest.addProperty("rgb_records", rgbIndex);
        manifest.addProperty("rgb_drop_records", rgbDropIndex);
        manifest.addProperty("rgb_capture_enabled", captureRgb);
        if (captureRgb) {
            manifest.addProperty("rgb_interval_ticks", rgbIntervalTicks);
            manifest.addProperty("rgb_downscale_factor", rgbDownscale);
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
        fields.add("start_tick_input_state");
        fields.add("derived_action_25d");
        fields.add("local_voxel_snapshot_5x7x7");
        fields.add("tracked_voxel_memory");
        manifest.add("captured_fields", fields);
        JsonArray notYetCaptured = new JsonArray();
        List.of("depth", "semantic_mask", "instance_mask", "raw_input", "action_25d")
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
