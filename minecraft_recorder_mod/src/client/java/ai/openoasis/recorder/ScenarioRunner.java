package ai.openoasis.recorder;

import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.util.Mth;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Relative;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.Items;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.Blocks;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import net.minecraft.world.phys.Vec3;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Set;

/** Deterministic controller used only by the isolated Loom collection profile. */
final class ScenarioRunner {
    static final String PROTOCOL = System.getProperty(
            "oasis.recorder.protocol", "legacy");
    static final String TRAJECTORY_DIRECTION = System.getProperty(
            "oasis.recorder.trajectory_direction", "legacy");
    static final String SCENARIO = System.getProperty("oasis.recorder.scenario", "");
    static final int VARIANT = Integer.getInteger("oasis.recorder.scenario_variant", 0);
    /** H12/H15 capture role for reference, evaluation, or Train camera schedules. */
    static final String CAPTURE_ROLE = System.getProperty(
            "oasis.recorder.capture_role", "unspecified");
    static final int ARENA_VARIANT = Integer.getInteger("oasis.recorder.arena_variant", 0);
    static final int LAYOUT_VARIANT = Integer.getInteger(
            "oasis.recorder.layout_variant", -1);
    static final String LAYOUT_CLASS = System.getProperty(
            "oasis.recorder.layout_class", "legacy");
    static final String GROUP_ID = System.getProperty("oasis.recorder.group_id", "legacy");
    static final String SCENE_ID = System.getProperty("oasis.recorder.scene_id", "legacy");
    static final long SCENE_SEED = Long.getLong("oasis.recorder.scene_seed", 0L);
    static final String BLUEPRINT_SHA256 = System.getProperty(
            "oasis.recorder.blueprint_sha256", "legacy");
    static final String SCENE_CONTRACT_SHA256 = System.getProperty(
            "oasis.recorder.scene_contract_sha256", "legacy");
    static final double TARGET_EYE_DISTANCE = Double.parseDouble(System.getProperty(
            "oasis.recorder.target_eye_distance", "NaN"));
    static final double TARGET_LATERAL_OFFSET_M = Double.parseDouble(System.getProperty(
            "oasis.recorder.target_lateral_offset_m", "0"));
    static final String TARGET_BLOCK_ID = System.getProperty(
            "oasis.recorder.target_block_id", "minecraft:grass_block");
    static final float REVISIT_YAW_OFFSET_DEG = Float.parseFloat(System.getProperty(
            "oasis.recorder.revisit_yaw_offset_deg", "0"));
    static final float REVISIT_PITCH_OFFSET_DEG = Float.parseFloat(System.getProperty(
            "oasis.recorder.revisit_pitch_offset_deg", "0"));
    /** Fixed P13-E trusted-reference views, held long enough for RGB readback. */
    static final float[] MULTIVIEW_CALIBRATION_YAW_OFFSETS_DEG = {
            0.0F, -30.0F, 30.0F, -60.0F, 60.0F, -90.0F, 90.0F, -105.0F, 105.0F
    };
    static final long MULTIVIEW_CALIBRATION_HOLD_TICKS = 14L;
    static final BlockPos TARGET = new BlockPos(
            Integer.getInteger("oasis.recorder.target_x", 5),
            Integer.getInteger("oasis.recorder.target_y", -60),
            Integer.getInteger("oasis.recorder.target_z", 32));
    private static boolean setupRequested;
    private static volatile boolean setupComplete;
    private static volatile Throwable setupFailure;
    private static boolean setupVerified;
    private static volatile Vec3 expectedPlayerPosition;
    private static volatile String arenaFingerprintSha256 = "unavailable";
    private static volatile String arenaContextFingerprintSha256 = "unavailable";
    private static boolean scriptedAttack;
    private static boolean scriptedUse;
    /**
     * One-tick, pre-mutation evidence for a scripted interaction.  The regular
     * tick record is intentionally post-tick, so without this receipt the
     * observed ray at destroy/place already points at the successor surface.
     */
    private static volatile JsonObject interactionReceipt;
    /**
     * The deterministic controller changes camera rotation before the recorder
     * samples keyboard input.  Preserve that command explicitly: observing the
     * post-command pose alone would incorrectly label scripted turns as zero.
     */
    private static volatile CameraCommand cameraCommand = CameraCommand.none();

    private ScenarioRunner() {
    }

    static boolean enabled() {
        return !SCENARIO.isBlank();
    }

    static boolean scriptedAttack() {
        return scriptedAttack;
    }

    static boolean scriptedUse() {
        return scriptedUse;
    }

    static CameraCommand cameraCommand() {
        return cameraCommand;
    }

    static JsonObject interactionReceipt() {
        return interactionReceipt == null ? null : interactionReceipt.deepCopy();
    }

    static String captureRole() {
        return CAPTURE_ROLE;
    }

    static void onStartTick(Minecraft client, long completedWorldTicks, long warmupTicks) {
        cameraCommand = CameraCommand.none();
        interactionReceipt = null;
        if (!enabled()) {
            return;
        }
        if (!setupRequested) {
            validateConfiguration();
            setupRequested = true;
            MinecraftServer server = client.getSingleplayerServer();
            if (server == null) {
                throw new IllegalStateException("controlled collection requires integrated server");
            }
            server.execute(() -> {
                try {
                    applyArena(server);
                    setupComplete = true;
                } catch (RuntimeException error) {
                    setupFailure = error;
                }
            });
        }
        if (completedWorldTicks < warmupTicks) {
            return;
        }
        if (setupFailure != null) {
            throw new IllegalStateException("controlled arena setup failed", setupFailure);
        }
        if (!setupComplete) {
            throw new IllegalStateException("controlled arena setup did not finish during warmup");
        }
        if (!setupVerified) {
            verifyClientSetup(client);
            setupVerified = true;
        }
        // A paused integrated server can still expose client-side predicted
        // block mutations to the recorder, but it cannot provide an
        // authoritative capture.  Fail before injecting any scripted camera
        // or interaction input so the Python collector can exclude the whole
        // session rather than mistaking a prediction rollback for placement.
        if (client.isPaused()) {
            scriptedAttack = false;
            scriptedUse = false;
            client.options.keyAttack.setDown(false);
            client.options.keyUse.setDown(false);
            throw new IllegalStateException(
                    "controlled collection paused before scripted action injection");
        }

        long tick = completedWorldTicks - warmupTicks;
        if (isV7()) {
            equipV7ClientTool(client, completedWorldTicks - warmupTicks);
        }
        applyCamera(client, tick);
        if (isV7()) {
            applyV7Interaction(client, tick);
            return;
        }
        long breakTick = 48L + VARIANT * 2L;
        long missTick = 126L + VARIANT * 2L;
        boolean attack = (SCENARIO.equals("break_revisit")
                && tick >= breakTick && tick < breakTick + 3)
                || (SCENARIO.equals("attack_miss")
                && tick >= missTick && tick < missTick + 3);
        client.options.keyAttack.setDown(attack);

        if (SCENARIO.equals("break_revisit") && tick == breakTick) {
            if (client.gameMode == null || client.hitResult == null
                    || client.hitResult.getType() != HitResult.Type.BLOCK
                    || !(client.hitResult instanceof BlockHitResult blockHit)
                    || !blockHit.getBlockPos().equals(TARGET)) {
                throw new IllegalStateException("scenario target is not under crosshair at break tick");
            }
            client.gameMode.startDestroyBlock(blockHit.getBlockPos(), blockHit.getDirection());
        } else if (SCENARIO.equals("attack_miss") && tick == missTick) {
            // A real local swing with no block-destroy request. This supplies an
            // attack-action negative while the authoritative target stays intact.
            client.player.swing(InteractionHand.MAIN_HAND);
        }
    }

    private static void applyV7Interaction(Minecraft client, long tick) {
        if (isPlacementProtocol()) {
            applyH9PlacementInteraction(client, tick);
            return;
        }
        long eventTick = 160L;
        scriptedAttack = !SCENARIO.equals("no_attack")
                && !isCalibration()
                && tick >= eventTick && tick < eventTick + 3L;
        client.options.keyAttack.setDown(false);
        if (!scriptedAttack || tick != eventTick) {
            return;
        }
        if (client.player == null) {
            throw new IllegalStateException("v7 scripted interaction requires a player");
        }
        client.player.swing(InteractionHand.MAIN_HAND);
        if (SCENARIO.equals("wrong_tool_attack")) {
            return;
        }
        if (!SCENARIO.equals("correct_tool_attack")) {
            throw new IllegalStateException("unexpected v7 attack scenario: " + SCENARIO);
        }
        if (client.gameMode == null || client.hitResult == null
                || client.hitResult.getType() != HitResult.Type.BLOCK
                || !(client.hitResult instanceof BlockHitResult blockHit)
                || !blockHit.getBlockPos().equals(TARGET)) {
            throw new IllegalStateException("v7 target is not under crosshair at event tick");
        }
        client.gameMode.startDestroyBlock(blockHit.getBlockPos(), blockHit.getDirection());
    }

    /**
     * H9/H10/H11 record a real Minecraft break-then-place transition at the
     * same authoritative target cell. This is State Spine/data capture only:
     * no OASIS or Visual Coupler code is involved here.
     */
    private static void applyH9PlacementInteraction(Minecraft client, long tick) {
        long breakTick = placementBreakTick();
        long placeTick = placementUseTick();
        boolean validBreak = SCENARIO.equals("correct_tool_break_place")
                || SCENARIO.equals("correct_tool_break_no_place")
                || SCENARIO.equals("correct_tool_break_no_inventory")
                || SCENARIO.equals("correct_tool_break_invalid_place");
        boolean placeIntent = SCENARIO.equals("correct_tool_break_place")
                || SCENARIO.equals("correct_tool_break_no_inventory")
                || SCENARIO.equals("correct_tool_break_invalid_place")
                || SCENARIO.equals("no_inventory_place");
        boolean missAttack = SCENARIO.equals("attack_miss_no_place");
        boolean rejectedPlacement = SCENARIO.equals("correct_tool_break_invalid_place")
                || SCENARIO.equals("no_inventory_place");
        scriptedAttack = validBreak || SCENARIO.equals("wrong_tool_attack_no_place")
                || missAttack;
        scriptedAttack = scriptedAttack && tick >= breakTick && tick < breakTick + 3L;
        scriptedUse = placeIntent && tick == placeTick;
        client.options.keyAttack.setDown(false);
        // The scripted use intent is recorded separately through
        // OasisRecorderClient.pendingInput.  Do not also press the vanilla
        // use key here: the explicit useItemOn call below is the sole
        // authoritative mutation path.  Setting both could process the same
        // interaction twice and place a second block on the new target face.
        client.options.keyUse.setDown(false);
        if (scriptedAttack && tick == breakTick) {
            if (missAttack) {
                recordRejectedInteractionReceipt(
                        "attack_rejected_miss", client, "center_ray_miss");
                if (client.player == null) {
                    throw new IllegalStateException("H16 miss attack requires a player");
                }
                client.player.swing(InteractionHand.MAIN_HAND);
                return;
            }
            if (client.player == null || client.gameMode == null || client.hitResult == null
                    || client.hitResult.getType() != HitResult.Type.BLOCK
                    || !(client.hitResult instanceof BlockHitResult blockHit)
                    || !blockHit.getBlockPos().equals(TARGET)) {
                throw new IllegalStateException("H9 target is not under the center ray at break tick");
            }
            recordInteractionReceipt("attack", client, blockHit);
            client.player.swing(InteractionHand.MAIN_HAND);
            if (validBreak) {
                client.gameMode.startDestroyBlock(blockHit.getBlockPos(), blockHit.getDirection());
            }
            return;
        }
        if (!scriptedUse) {
            return;
        }
        if (rejectedPlacement) {
            recordRejectedInteractionReceipt(
                    SCENARIO.equals("no_inventory_place")
                            ? "use_rejected_no_inventory"
                            : "use_rejected_invalid_support",
                    client,
                    SCENARIO.equals("no_inventory_place")
                            ? "inventory_empty"
                            : "center_ray_not_grass_top_face");
            if (client.player == null) {
                throw new IllegalStateException("H16 rejected placement requires a player");
            }
            client.player.swing(InteractionHand.MAIN_HAND);
            return;
        }
        if (client.player == null || client.gameMode == null || client.hitResult == null
                || client.hitResult.getType() != HitResult.Type.BLOCK
                || !(client.hitResult instanceof BlockHitResult blockHit)
                || !blockHit.getBlockPos().equals(TARGET.below())
                || blockHit.getDirection() != Direction.UP) {
            throw new IllegalStateException(
                    "H9 placement support is not under the center ray at place tick");
        }
        recordInteractionReceipt("use", client, blockHit);
        client.player.swing(InteractionHand.MAIN_HAND);
        client.gameMode.useItemOn(client.player, InteractionHand.MAIN_HAND, blockHit);
    }

    private static void recordInteractionReceipt(
            String kind, Minecraft client, BlockHitResult blockHit) {
        JsonObject receipt = new JsonObject();
        receipt.addProperty("semantics", "pre_mutation_scripted_interaction_evidence");
        receipt.addProperty("kind", kind);
        JsonObject hit = new JsonObject();
        JsonArray position = new JsonArray();
        position.add(blockHit.getBlockPos().getX());
        position.add(blockHit.getBlockPos().getY());
        position.add(blockHit.getBlockPos().getZ());
        hit.add("block_pos", position);
        hit.addProperty("face", blockHit.getDirection().getName());
        hit.addProperty("block_id", BuiltInRegistries.BLOCK.getKey(
                client.level.getBlockState(blockHit.getBlockPos()).getBlock()).toString());
        receipt.add("pre_center_hit", hit);
        receipt.addProperty("target_present_before",
                !client.level.getBlockState(TARGET).isAir());
        receipt.addProperty("selected_hotbar_slot", client.player.getInventory().getSelectedSlot() + 1);
        ItemStack held = client.player.getMainHandItem();
        receipt.addProperty("selected_item_id",
                BuiltInRegistries.ITEM.getKey(held.getItem()).toString());
        receipt.addProperty("selected_item_count", held.getCount());
        interactionReceipt = receipt;
    }

    /** Record a State-Spine fail-closed interaction without mutating Minecraft. */
    private static void recordRejectedInteractionReceipt(
            String kind, Minecraft client, String rejectionReason) {
        JsonObject receipt = new JsonObject();
        receipt.addProperty("semantics", "pre_mutation_scripted_interaction_evidence");
        receipt.addProperty("kind", kind);
        receipt.addProperty("rejection_reason", rejectionReason);
        receipt.addProperty("target_present_before",
                !client.level.getBlockState(TARGET).isAir());
        receipt.addProperty("selected_hotbar_slot", client.player.getInventory().getSelectedSlot() + 1);
        ItemStack held = client.player.getMainHandItem();
        receipt.addProperty("selected_item_id",
                BuiltInRegistries.ITEM.getKey(held.getItem()).toString());
        receipt.addProperty("selected_item_count", held.getCount());
        if (client.hitResult instanceof BlockHitResult blockHit) {
            JsonObject hit = new JsonObject();
            JsonArray position = new JsonArray();
            position.add(blockHit.getBlockPos().getX());
            position.add(blockHit.getBlockPos().getY());
            position.add(blockHit.getBlockPos().getZ());
            hit.add("block_pos", position);
            hit.addProperty("face", blockHit.getDirection().getName());
            hit.addProperty("block_id", BuiltInRegistries.BLOCK.getKey(
                    client.level.getBlockState(blockHit.getBlockPos()).getBlock()).toString());
            receipt.add("pre_center_hit", hit);
        }
        interactionReceipt = receipt;
    }

    private static void validateConfiguration() {
        if (isV7()) {
            if (!SCENARIO.equals("correct_tool_attack")
                    && !SCENARIO.equals("wrong_tool_attack")
                    && !SCENARIO.equals("no_attack")
                    && !SCENARIO.equals("correct_tool_break_place")
                    && !SCENARIO.equals("correct_tool_break_no_place")
                    && !SCENARIO.equals("correct_tool_break_no_inventory")
                    && !SCENARIO.equals("wrong_tool_attack_no_place")
                    && !SCENARIO.equals("attack_miss_no_place")
                    && !SCENARIO.equals("correct_tool_break_invalid_place")
                    && !SCENARIO.equals("no_inventory_place")
                    && !SCENARIO.equals("destroyed_calibration")
                    && !SCENARIO.equals("intact_multiview_calibration")
                    && !SCENARIO.equals("destroyed_multiview_calibration")) {
                throw new IllegalArgumentException("unknown v7 scenario: " + SCENARIO);
            }
            if (!TRAJECTORY_DIRECTION.equals("right")
                    && !TRAJECTORY_DIRECTION.equals("left")
                    && !(isCalibration()
                    && TRAJECTORY_DIRECTION.equals("calibration"))) {
                throw new IllegalArgumentException(
                        "v7 trajectory direction must be right, left or calibration");
            }
            if (!LAYOUT_CLASS.equals("open")
                    && !LAYOUT_CLASS.equals("side_pillars")
                    && !LAYOUT_CLASS.equals("low_wall")
                    && !LAYOUT_CLASS.equals("stripe")
                    && !(isPoseP4() && LAYOUT_CLASS.equals("natural_grove"))
                    && !(isPoseP4() && LAYOUT_CLASS.equals("natural_ridge"))
                    && !(isPoseP4() && LAYOUT_CLASS.equals("surface_backdrop"))) {
                throw new IllegalArgumentException(
                        "unknown v7 layout class: " + LAYOUT_CLASS);
            }
            if (!Double.isFinite(TARGET_LATERAL_OFFSET_M)
                    || Math.abs(TARGET_LATERAL_OFFSET_M) > 0.75) {
                throw new IllegalArgumentException(
                        "v7 target lateral offset must be in [-0.75, 0.75]");
            }
            if (isH12ReferenceEvaluationPlacement()
                    && !CAPTURE_ROLE.equals("reference")
                    && !CAPTURE_ROLE.equals("evaluation")) {
                throw new IllegalArgumentException(
                        "H12 capture role must be reference or evaluation");
            }
            if (isH15BoundaryResidualPlacement()
                    && !CAPTURE_ROLE.equals("train")
                    && !CAPTURE_ROLE.equals("reference")
                    && !CAPTURE_ROLE.equals("evaluation")) {
                throw new IllegalArgumentException(
                        "H15 capture role must be train, reference or evaluation");
            }
        } else if (!SCENARIO.equals("break_revisit")
                && !SCENARIO.equals("no_attack_revisit")
                && !SCENARIO.equals("attack_miss")) {
            throw new IllegalArgumentException("unknown controlled scenario: " + SCENARIO);
        }
        if (VARIANT < 0 || VARIANT > 3) {
            throw new IllegalArgumentException("scenario variant must be in [0, 3]");
        }
        if (ARENA_VARIANT < 0 || ARENA_VARIANT > 3) {
            throw new IllegalArgumentException("arena variant must be in [0, 3]");
        }
        // 10 is the H6-2 Train-only surface-backed positive control; 11 is
        // the separately declared H7 Dev configuration. Existing P4 variants
        // 0..9 remain byte-for-byte unchanged.
        int maximumLayoutVariant = isPoseP4() ? 11 : 5;
        if (LAYOUT_VARIANT < -1 || LAYOUT_VARIANT > maximumLayoutVariant) {
            throw new IllegalArgumentException(
                    "layout variant must be in [-1, "
                            + maximumLayoutVariant + "]");
        }
        if (LAYOUT_VARIANT >= 0) {
            if (SCENE_ID.isBlank() || SCENE_ID.equals("legacy")) {
                throw new IllegalArgumentException("v4 scene_id must be explicit");
            }
            if (!BLUEPRINT_SHA256.matches("[0-9a-f]{64}")) {
                throw new IllegalArgumentException("v4 blueprint_sha256 must be lowercase SHA-256");
            }
            if (!SCENE_CONTRACT_SHA256.matches("[0-9a-f]{64}")) {
                throw new IllegalArgumentException(
                        "v4 scene_contract_sha256 must be lowercase SHA-256");
            }
            double maximumDistance = isV7() ? 4.5 : 3.5;
            if (!Double.isFinite(TARGET_EYE_DISTANCE)
                    || TARGET_EYE_DISTANCE < 1.5
                    || TARGET_EYE_DISTANCE > maximumDistance) {
                throw new IllegalArgumentException(
                        "target eye distance is outside the controlled range");
            }
        }
        if (!Float.isFinite(REVISIT_YAW_OFFSET_DEG)
                || Math.abs(REVISIT_YAW_OFFSET_DEG) > 25.0F
                || !Float.isFinite(REVISIT_PITCH_OFFSET_DEG)
                || Math.abs(REVISIT_PITCH_OFFSET_DEG) > 12.0F) {
            throw new IllegalArgumentException("unsafe revisit view offset");
        }
        targetBlock();
    }

    private static boolean isV7() {
        return PROTOCOL.equals("state_spine_visual_coupler_multiscene_v7_20260725")
                || PROTOCOL.equals("state_spine_pose_trajectory_p4_20260730")
                || isPlacementProtocol();
    }

    private static boolean isH9Placement() {
        return PROTOCOL.equals("state_spine_placement_h9_20260809");
    }

    /**
     * A separate protocol for a target resting on visible grass.  It must not
     * be mixed with H9's suspended-target support-anchor data.
     */
    private static boolean isH10GroundPlacement() {
        return PROTOCOL.equals("state_spine_ground_placement_h10_20260809");
    }

    /**
     * H11 is deliberately a new capture family.  It preserves H10 geometry
     * but gives every lifecycle version a short, visible small-turn window.
     */
    private static boolean isH11GroundPlacement() {
        return PROTOCOL.equals("state_spine_ground_placement_h11_20260810");
    }

    /**
     * H12 keeps the H11 ground interaction contract but uses two independent
     * camera schedules: a reference-only multi-view session and an
     * evaluation-only interleaved-view session.  The role is intentionally a
     * capture metadata boundary, not a gameplay/state transition input.
     */
    private static boolean isH12ReferenceEvaluationPlacement() {
        return PROTOCOL.equals("state_spine_ground_reference_eval_h12_20260810");
    }

    /**
     * H15 is an isolated successor to H12. It records clean, settled
     * reference/query views for a reference-conditioned boundary-residual
     * Coupler without changing the real break/place State Spine contract.
     */
    private static boolean isH15BoundaryResidualPlacement() {
        return PROTOCOL.equals("state_spine_boundary_residual_h15_20260811");
    }

    /**
     * H16 is a State-Spine-only contract benchmark.  It deliberately reuses
     * the grounded single-target arena but adds explicit no-op and rejected
     * interaction cases.  It is not visual-model data and never changes an
     * earlier H9--H15 protocol.
     */
    private static boolean isH16ContractBenchmark() {
        return PROTOCOL.equals("state_spine_contract_h16_20260813");
    }

    private static boolean isGroundPlacement() {
        return isH10GroundPlacement() || isH11GroundPlacement()
                || isH12ReferenceEvaluationPlacement()
                || isH15BoundaryResidualPlacement()
                || isH16ContractBenchmark();
    }

    private static boolean isPlacementProtocol() {
        return isH9Placement() || isH10GroundPlacement() || isH11GroundPlacement()
                || isH12ReferenceEvaluationPlacement()
                || isH15BoundaryResidualPlacement()
                || isH16ContractBenchmark();
    }

    private static long placementBreakTick() {
        if (isH15BoundaryResidualPlacement() && CAPTURE_ROLE.equals("train")) {
            return 180L;
        }
        return (isH12ReferenceEvaluationPlacement()
                || isH15BoundaryResidualPlacement()) ? 120L : 160L;
    }

    private static long placementUseTick() {
        if (isH15BoundaryResidualPlacement() && CAPTURE_ROLE.equals("train")) {
            return 410L;
        }
        if (isH12ReferenceEvaluationPlacement()
                || isH15BoundaryResidualPlacement()) {
            return 296L;
        }
        return isH11GroundPlacement() ? 230L : 170L;
    }

    private static boolean isPoseP4() {
        // H9-A deliberately reuses the already-validated P4 Dev geometry for
        // a state/data semantics pilot; it does not reuse any OASIS result.
        return PROTOCOL.equals("state_spine_pose_trajectory_p4_20260730")
                || isPlacementProtocol();
    }

    private static boolean isMultiviewCalibration() {
        return SCENARIO.equals("intact_multiview_calibration")
                || SCENARIO.equals("destroyed_multiview_calibration");
    }

    private static boolean isCalibration() {
        return SCENARIO.equals("destroyed_calibration") || isMultiviewCalibration();
    }

    private static boolean isDestroyedCalibration() {
        return SCENARIO.equals("destroyed_calibration")
                || SCENARIO.equals("destroyed_multiview_calibration");
    }

    private static Block targetBlock() {
        return switch (TARGET_BLOCK_ID) {
            case "minecraft:grass_block" -> Blocks.GRASS_BLOCK;
            case "minecraft:dirt" -> Blocks.DIRT;
            case "minecraft:stone" -> Blocks.STONE;
            case "minecraft:oak_log" -> Blocks.OAK_LOG;
            default -> throw new IllegalArgumentException(
                    "unsupported controlled target block: " + TARGET_BLOCK_ID);
        };
    }

    /** Build deterministic real-engine geometry; the save is reset before every episode. */
    private static void applyArena(MinecraftServer server) {
        var level = server.overworld();
        if (LAYOUT_VARIANT >= 0) {
            if (isV7()) {
                applyV7Arena(level);
            } else {
                applyV4Arena(level);
            }
            if (isV7() && isDestroyedCalibration()) {
                level.setBlockAndUpdate(TARGET, Blocks.AIR.defaultBlockState());
            }
            if (isV7()) {
                equipV7Tool(server);
            }
            teleportPlayer(server);
            arenaFingerprintSha256 = expandedArenaFingerprint(level, false);
            arenaContextFingerprintSha256 = expandedArenaFingerprint(level, true);
            return;
        }
        level.setBlockAndUpdate(TARGET, targetBlock().defaultBlockState());
        switch (ARENA_VARIANT) {
            case 0 -> {
                // Clean reference arena.
            }
            case 1 -> {
                level.setBlockAndUpdate(TARGET.offset(-3, 0, 2),
                        Blocks.STONE.defaultBlockState());
                level.setBlockAndUpdate(TARGET.offset(-3, 1, 2),
                        Blocks.STONE.defaultBlockState());
                level.setBlockAndUpdate(TARGET.offset(3, 0, 3),
                        Blocks.DIRT.defaultBlockState());
            }
            case 2 -> {
                level.setBlockAndUpdate(TARGET.offset(-3, 0, 2),
                        Blocks.OAK_LOG.defaultBlockState());
                level.setBlockAndUpdate(TARGET.offset(-3, 1, 2),
                        Blocks.OAK_LOG.defaultBlockState());
                level.setBlockAndUpdate(TARGET.offset(3, 0, 2),
                        Blocks.OAK_LOG.defaultBlockState());
                level.setBlockAndUpdate(TARGET.offset(3, 1, 2),
                        Blocks.OAK_LOG.defaultBlockState());
            }
            case 3 -> {
                for (int dx = -3; dx <= 3; dx++) {
                    if (dx != 0) {
                        Block block = Math.floorMod(dx, 2) == 0 ? Blocks.STONE : Blocks.DIRT;
                        level.setBlockAndUpdate(TARGET.offset(dx, 0, 3),
                                block.defaultBlockState());
                    }
                }
            }
            default -> throw new IllegalStateException("unreachable arena variant");
        }
    }

    private static void applyV7Arena(net.minecraft.server.level.ServerLevel level) {
        for (int dx = -5; dx <= 5; dx++) {
            for (int dy = 0; dy <= 5; dy++) {
                for (int dz = -2; dz <= 6; dz++) {
                    level.setBlockAndUpdate(TARGET.offset(dx, dy, dz),
                            Blocks.AIR.defaultBlockState());
                }
            }
        }
        level.setBlockAndUpdate(TARGET, targetBlock().defaultBlockState());
        if (isH16ContractBenchmark() && SCENARIO.equals("no_inventory_place")) {
            // This counterfactual starts with the authoritative target absent
            // and an empty State Spine inventory.  The scripted use is
            // recorded as a rejected attempt, never passed to the engine.
            level.setBlockAndUpdate(TARGET, Blocks.AIR.defaultBlockState());
        }
        if (isH9Placement()) {
            // P4's target is intentionally suspended above the flat-world
            // floor. H9-A needs one real adjacent face to test normal
            // Minecraft placement, so add a fixed support only in this new
            // Dev-only semantic pilot. It is never part of P4/OASIS data.
            level.setBlockAndUpdate(TARGET.below(), Blocks.STONE.defaultBlockState());
        }
        if (isGroundPlacement()) {
            // H10/H11 targets are physically grounded.  After removal, rays
            // through its aperture see the grass top surface that a visual
            // model must reconstruct; this is engine geometry, not an overlay.
            for (int dx = -12; dx <= 12; dx++) {
                for (int dz = -10; dz <= 14; dz++) {
                    level.setBlockAndUpdate(TARGET.offset(dx, -1, dz),
                            Blocks.GRASS_BLOCK.defaultBlockState());
                }
            }
        }
        int parity = Math.floorMod((int) SCENE_SEED, 2);
        switch (LAYOUT_CLASS) {
            case "open" -> {
                int side = parity == 0 ? -1 : 1;
                level.setBlockAndUpdate(TARGET.offset(side * 3, 0, 4),
                        Blocks.STONE.defaultBlockState());
                level.setBlockAndUpdate(TARGET.offset(-side * 4, 0, 5),
                        Blocks.GRASS_BLOCK.defaultBlockState());
            }
            case "side_pillars" -> {
                int leftHeight = parity == 0 ? 2 : 3;
                int rightHeight = parity == 0 ? 3 : 2;
                for (int dy = 0; dy < leftHeight; dy++) {
                    level.setBlockAndUpdate(TARGET.offset(-3, dy, 4),
                            Blocks.OAK_LOG.defaultBlockState());
                }
                for (int dy = 0; dy < rightHeight; dy++) {
                    level.setBlockAndUpdate(TARGET.offset(3, dy, 4),
                            Blocks.STONE.defaultBlockState());
                }
            }
            case "low_wall" -> {
                for (int dx = -4; dx <= 4; dx++) {
                    Block block = Math.floorMod(dx + parity, 3) == 0
                            ? Blocks.STONE : Blocks.GRASS_BLOCK;
                    level.setBlockAndUpdate(TARGET.offset(dx, 0, 4),
                            block.defaultBlockState());
                }
            }
            case "stripe" -> {
                for (int dx = -4; dx <= 4; dx++) {
                    Block block = Math.floorMod(dx + parity, 2) == 0
                            ? Blocks.STONE : Blocks.DIRT;
                    level.setBlockAndUpdate(TARGET.offset(dx, 0, 4),
                            block.defaultBlockState());
                    level.setBlockAndUpdate(TARGET.offset(dx, 1, 4),
                        block.defaultBlockState());
                }
            }
            case "natural_grove" -> {
                // Compact tree-and-bush context. Everything remains behind or
                // beside the target so the initial center ray stays exact.
                int phase = Math.max(0, LAYOUT_VARIANT / 2);
                int inset = phase % 2;
                addTree(level, -4 + inset, 3 + inset,
                        3 + inset, Blocks.OAK_LOG);
                addTree(level, 4 - inset, 5 - inset,
                        2 + inset, Blocks.OAK_LOG);
                for (int dx = -5; dx <= 5; dx++) {
                    if (Math.floorMod(dx + parity + phase, 3) == 0) {
                        level.setBlockAndUpdate(TARGET.offset(dx, 0, 6),
                                Blocks.OAK_LEAVES.defaultBlockState());
                    }
                }
                level.setBlockAndUpdate(TARGET.offset(-2 + inset, 0, 4),
                        Blocks.DIRT.defaultBlockState());
                level.setBlockAndUpdate(TARGET.offset(2 - inset, 0, 3),
                        Blocks.GRASS_BLOCK.defaultBlockState());
            }
            case "natural_ridge" -> {
                // Irregular stepped terrain produces depth and parallax without
                // introducing entities or nondeterministic vegetation ticks.
                int phase = Math.max(0, (LAYOUT_VARIANT - 1) / 2);
                for (int dx = -5; dx <= 5; dx++) {
                    int height = 1 + Math.floorMod(
                            dx * dx + parity + phase, 3);
                    int z = 4 + Math.floorMod(dx + parity + phase, 2);
                    for (int dy = 0; dy < height; dy++) {
                        Block block = dy == height - 1
                                ? Blocks.GRASS_BLOCK : Blocks.DIRT;
                        level.setBlockAndUpdate(TARGET.offset(dx, dy, z),
                                block.defaultBlockState());
                    }
                }
                for (int dy = 0; dy < 3; dy++) {
                    level.setBlockAndUpdate(TARGET.offset(
                                    parity == 0 ? -4 : 4, dy, 2),
                            Blocks.OAK_LOG.defaultBlockState());
                }
                level.setBlockAndUpdate(TARGET.offset(
                                parity == 0 ? 4 : -4, 0, 3),
                        Blocks.STONE.defaultBlockState());
            }
            case "surface_backdrop" -> {
                // H6-2's deliberately surface-supported positive control.
                // This is real Minecraft geometry, not a final-frame overlay:
                // after the target is removed, rays through its canonical
                // aperture encounter this fixed opaque, mildly textured plane.
                // Variant 10 is the 11 x 5 H6-2 Train positive control.
                // Variant 11 is a separately declared 13 x 6 H7 Dev scene
                // with a different target/camera/seed/backdrop variation.
                boolean h7DevBackdrop = LAYOUT_VARIANT == 11;
                int halfWidth = h7DevBackdrop ? 6 : 5;
                int maxHeight = h7DevBackdrop ? 5 : 4;
                int backdropZ = h7DevBackdrop ? 5 : 4;
                for (int dx = -halfWidth; dx <= halfWidth; dx++) {
                    for (int dy = 0; dy <= maxHeight; dy++) {
                        Block block = Math.floorMod(
                                dx * (h7DevBackdrop ? 5 : 3) + dy + parity, 3) == 0
                                ? Blocks.STONE
                                : (dy == maxHeight ? Blocks.GRASS_BLOCK : Blocks.DIRT);
                        level.setBlockAndUpdate(TARGET.offset(dx, dy, backdropZ),
                                block.defaultBlockState());
                    }
                }
            }
            default -> throw new IllegalStateException(
                    "unreachable v7 layout class");
        }
    }

    private static void addTree(
            net.minecraft.server.level.ServerLevel level,
            int dx, int dz, int height, Block log) {
        for (int dy = 0; dy < height; dy++) {
            level.setBlockAndUpdate(TARGET.offset(dx, dy, dz),
                    log.defaultBlockState());
        }
        int crownY = height - 1;
        for (int ox = -1; ox <= 1; ox++) {
            for (int oz = -1; oz <= 1; oz++) {
                if (Math.abs(ox) + Math.abs(oz) <= 1) {
                    level.setBlockAndUpdate(
                            TARGET.offset(dx + ox, crownY, dz + oz),
                            Blocks.OAK_LEAVES.defaultBlockState());
                }
            }
        }
        level.setBlockAndUpdate(TARGET.offset(dx, crownY + 1, dz),
                Blocks.OAK_LEAVES.defaultBlockState());
    }

    private static void equipV7Tool(MinecraftServer server) {
        if (server.getPlayerList().getPlayers().size() != 1) {
            throw new IllegalStateException(
                    "controlled collection requires exactly one integrated-server player");
        }
        ServerPlayer player = server.getPlayerList().getPlayers().getFirst();
        player.getInventory().clearContent();
        player.getInventory().setSelectedSlot(0);
        player.getInventory().setSelectedItem(new ItemStack(selectedV7Tool()));
        if (isPlacementProtocol() && !SCENARIO.equals("correct_tool_break_no_inventory")
                && !SCENARIO.equals("no_inventory_place")) {
            player.getInventory().setItem(1, new ItemStack(targetBlock().asItem(), 1));
        }
        player.getInventory().setChanged();
        player.inventoryMenu.broadcastChanges();
    }

    private static void equipV7ClientTool(Minecraft client, long tick) {
        if (client.player == null) {
            throw new IllegalStateException("v7 tool sync requires a client player");
        }
        boolean usePlacementStack = isPlacementProtocol()
                && (SCENARIO.equals("correct_tool_break_place")
                || SCENARIO.equals("correct_tool_break_no_inventory")
                || SCENARIO.equals("correct_tool_break_invalid_place")
                || SCENARIO.equals("no_inventory_place"))
                && tick >= placementUseTick() - 2L && tick <= placementUseTick();
        client.player.getInventory().setItem(0, new ItemStack(selectedV7Tool()));
        if (isPlacementProtocol() && !SCENARIO.equals("correct_tool_break_no_inventory")
                && !SCENARIO.equals("no_inventory_place")) {
            client.player.getInventory().setItem(1, new ItemStack(targetBlock().asItem(), 1));
        }
        client.player.getInventory().setSelectedSlot(usePlacementStack ? 1 : 0);
    }

    private static net.minecraft.world.item.Item selectedV7Tool() {
        if (SCENARIO.equals("wrong_tool_attack")
                || SCENARIO.equals("wrong_tool_attack_no_place")) {
            return switch (TARGET_BLOCK_ID) {
                case "minecraft:stone" -> Items.DIAMOND_SHOVEL;
                case "minecraft:oak_log" -> Items.DIAMOND_PICKAXE;
                default -> Items.DIAMOND_PICKAXE;
            };
        }
        return switch (TARGET_BLOCK_ID) {
            case "minecraft:stone" -> Items.DIAMOND_PICKAXE;
            case "minecraft:oak_log" -> Items.DIAMOND_AXE;
            default -> Items.DIAMOND_SHOVEL;
        };
    }

    /**
     * V4 scenes separate scale from context.  Layout variants 0--3 are
     * development/training instances and 4--5 are reserved for sealed blind
     * scenes.  All geometry stays behind or beside the target, so the target
     * remains the first center-raycast hit.
     */
    private static void applyV4Arena(net.minecraft.server.level.ServerLevel level) {
        for (int dx = -5; dx <= 5; dx++) {
            for (int dy = 0; dy <= 5; dy++) {
                for (int dz = -2; dz <= 6; dz++) {
                    level.setBlockAndUpdate(TARGET.offset(dx, dy, dz),
                            Blocks.AIR.defaultBlockState());
                }
            }
        }
        level.setBlockAndUpdate(TARGET, targetBlock().defaultBlockState());
        int variant = LAYOUT_VARIANT;
        int parity = Math.floorMod(variant + (int) SCENE_SEED, 2);
        switch (ARENA_VARIANT) {
            case 0 -> {
                // Open field with sparse asymmetric landmarks.
                int side = parity == 0 ? -1 : 1;
                int firstX = side * (3 + variant % 2);
                int secondX = -side * (4 - variant % 2);
                for (int dy = 0; dy < 1 + variant % 3; dy++) {
                    level.setBlockAndUpdate(TARGET.offset(firstX, dy, 4),
                            Blocks.STONE.defaultBlockState());
                }
                level.setBlockAndUpdate(TARGET.offset(secondX, 0, 5),
                        Blocks.GRASS_BLOCK.defaultBlockState());
            }
            case 1 -> {
                // A striped wall one visual layer behind the target.
                int wallZ = 4 + variant % 2;
                for (int dx = -4; dx <= 4; dx++) {
                    Block block = Math.floorMod(dx + variant, 2) == 0
                            ? Blocks.STONE : Blocks.DIRT;
                    level.setBlockAndUpdate(TARGET.offset(dx, 0, wallZ),
                            block.defaultBlockState());
                    if (Math.floorMod(dx + variant, 3) == 0) {
                        level.setBlockAndUpdate(TARGET.offset(dx, 1, wallZ),
                                block.defaultBlockState());
                    }
                }
            }
            case 2 -> {
                // An asymmetric log frame with an unobstructed center opening.
                int width = 2 + variant % 2;
                int heightLeft = 2 + Math.floorMod(variant, 3);
                int heightRight = 2 + Math.floorMod(variant + 1, 3);
                for (int dy = 0; dy < heightLeft; dy++) {
                    level.setBlockAndUpdate(TARGET.offset(-width, dy, 4),
                            Blocks.OAK_LOG.defaultBlockState());
                }
                for (int dy = 0; dy < heightRight; dy++) {
                    level.setBlockAndUpdate(TARGET.offset(width, dy, 4),
                            Blocks.OAK_LOG.defaultBlockState());
                }
                int lintelY = Math.min(heightLeft, heightRight) - 1;
                for (int dx = -width + 1; dx < width; dx++) {
                    if (dx != 0) {
                        level.setBlockAndUpdate(TARGET.offset(dx, lintelY, 4),
                                Blocks.OAK_LOG.defaultBlockState());
                    }
                }
            }
            case 3 -> {
                // Mixed-material stepped ridge with variant-dependent phase.
                for (int dx = -4; dx <= 4; dx++) {
                    if (dx == 0) {
                        continue;
                    }
                    int height = 1 + Math.floorMod(dx + variant, 3);
                    Block block = Math.floorMod(dx + variant, 2) == 0
                            ? Blocks.STONE : Blocks.DIRT;
                    for (int dy = 0; dy < height; dy++) {
                        level.setBlockAndUpdate(TARGET.offset(dx, dy, 4),
                                block.defaultBlockState());
                    }
                }
                level.setBlockAndUpdate(TARGET.offset(
                                parity == 0 ? -4 : 4, 0, 5),
                        Blocks.OAK_LOG.defaultBlockState());
            }
            default -> throw new IllegalStateException("unreachable arena variant");
        }
    }

    private static void teleportPlayer(MinecraftServer server) {
        if (server.getPlayerList().getPlayers().size() != 1) {
            throw new IllegalStateException(
                    "controlled collection requires exactly one integrated-server player");
        }
        ServerPlayer player = server.getPlayerList().getPlayers().getFirst();
        // In H10 the player's feet stand on the grass top, producing a
        // downward first-person view that includes both target and ground.
        double footY = isGroundPlacement() ? TARGET.getY() : TARGET.getY() - 1.0;
        double eyeY = footY + player.getEyeHeight();
        double faceY = TARGET.getY() + 0.5;
        double vertical = faceY - eyeY;
        if (TARGET_EYE_DISTANCE <= Math.abs(vertical)) {
            throw new IllegalArgumentException(
                    "target eye distance is geometrically impossible");
        }
        double lateral = isV7() ? TARGET_LATERAL_OFFSET_M : 0.0;
        double forwardSquared = TARGET_EYE_DISTANCE * TARGET_EYE_DISTANCE
                - vertical * vertical - lateral * lateral;
        if (forwardSquared <= 0.0) {
            throw new IllegalArgumentException(
                    "target distance/lateral offset is geometrically impossible");
        }
        double forward = Math.sqrt(forwardSquared);
        double x = TARGET.getX() + 0.5 - lateral;
        double z = TARGET.getZ() - forward;
        double planar = Math.sqrt(lateral * lateral + forward * forward);
        float yaw = (float) Math.toDegrees(Math.atan2(-lateral, forward));
        float pitch = (float) Math.toDegrees(Math.atan2(-vertical, planar));
        boolean teleported = player.teleportTo(
                server.overworld(), x, footY, z, Set.of(), yaw, pitch, false);
        if (!teleported) {
            throw new IllegalStateException("controlled player teleport failed");
        }
        player.setDeltaMovement(Vec3.ZERO);
        expectedPlayerPosition = new Vec3(x, footY, z);
    }

    private static void verifyClientSetup(Minecraft client) {
        if (LAYOUT_VARIANT < 0) {
            return;
        }
        if (expectedPlayerPosition == null
                || client.player.position().distanceTo(expectedPlayerPosition) > 1.0e-4) {
            throw new IllegalStateException("controlled teleport did not synchronize to client");
        }
        if (isV7() && isCalibration()) {
            return;
        }
        if (isH16ContractBenchmark() && SCENARIO.equals("no_inventory_place")) {
            // This negative case is intentionally initialized with an absent
            // target, so the normal target-face ray assertion is inapplicable.
            // The later scripted use is audited through its explicit rejected
            // receipt and must not mutate the world.
            if (!client.level.getBlockState(TARGET).isAir()) {
                throw new IllegalStateException("H16 no-inventory target must start absent");
            }
            return;
        }
        if (!(client.hitResult instanceof BlockHitResult blockHit)
                || client.hitResult.getType() != HitResult.Type.BLOCK
                || !blockHit.getBlockPos().equals(TARGET)
                || !blockHit.getDirection().getName().equals("north")) {
            throw new IllegalStateException("controlled target is not the north-face center hit");
        }
        double measured = client.player.getEyePosition()
                .distanceTo(blockHit.getLocation());
        if (Math.abs(measured - TARGET_EYE_DISTANCE) > 5.0e-3) {
            throw new IllegalStateException(
                    "controlled raycast distance mismatch: " + measured);
        }
    }

    private static String expandedArenaFingerprint(
            net.minecraft.server.level.ServerLevel level, boolean targetSentinel) {
        StringBuilder value = new StringBuilder();
        for (int dy = -2; dy <= 4; dy++) {
            for (int dz = -2; dz <= 6; dz++) {
                for (int dx = -5; dx <= 5; dx++) {
                    BlockPos pos = TARGET.offset(dx, dy, dz);
                    value.append(dx).append(',')
                            .append(dy).append(',')
                            .append(dz).append('=');
                    if (targetSentinel && pos.equals(TARGET)) {
                        value.append("<TARGET>");
                    } else {
                        value.append(BuiltInRegistries.BLOCK.getKey(
                                level.getBlockState(pos).getBlock()));
                    }
                    value.append('\n');
                }
            }
        }
        return sha256(value.toString());
    }

    static String arenaFingerprintSha256() {
        return arenaFingerprintSha256;
    }

    static String arenaContextFingerprintSha256() {
        return arenaContextFingerprintSha256;
    }

    private static String sha256(String value) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            return HexFormat.of().formatHex(digest.digest(
                    value.getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("SHA-256 unavailable", impossible);
        }
    }

    private static void applyCamera(Minecraft client, long tick) {
        Vec3 eye = client.player.getEyePosition();
        double dx = TARGET.getX() + 0.5 - eye.x;
        double dy = TARGET.getY() + 0.5 - eye.y;
        double aimZ = LAYOUT_VARIANT >= 0 ? TARGET.getZ() : TARGET.getZ() + 0.5;
        double dz = aimZ - eye.z;
        float aimYaw = (float) Math.toDegrees(Math.atan2(-dx, dz));
        float aimPitch = (float) Math.toDegrees(Math.atan2(-dy, Math.sqrt(dx * dx + dz * dz)));

        if (isV7()) {
            applyV7Camera(client, tick, aimYaw, aimPitch);
            return;
        }

        long turnStart = 82L + VARIANT * 2L;
        long turnEnd = turnStart + 28L;
        long returnStart = 154L + VARIANT * 2L;
        long returnEnd = returnStart + 28L;
        float direction = VARIANT % 2 == 0 ? 1.0F : -1.0F;
        float awayYaw = aimYaw + direction * (105.0F + VARIANT * 4.0F);
        float revisitYaw = aimYaw + REVISIT_YAW_OFFSET_DEG;
        float revisitPitch = aimPitch + REVISIT_PITCH_OFFSET_DEG;
        float yaw;
        float pitch;
        if (tick < turnStart) {
            yaw = aimYaw;
            pitch = aimPitch;
        } else if (tick < turnEnd) {
            float alpha = (float) (tick - turnStart) / (turnEnd - turnStart);
            yaw = lerp(aimYaw, awayYaw, smoothStep(alpha));
            pitch = lerp(aimPitch, 5.0F + VARIANT, smoothStep(alpha));
        } else if (tick < returnStart) {
            yaw = awayYaw;
            pitch = 5.0F + VARIANT;
        } else if (tick < returnEnd) {
            float alpha = (float) (tick - returnStart) / (returnEnd - returnStart);
            yaw = lerp(awayYaw, revisitYaw, smoothStep(alpha));
            pitch = lerp(5.0F + VARIANT, revisitPitch, smoothStep(alpha));
        } else {
            yaw = revisitYaw;
            pitch = revisitPitch;
        }
        setCamera(client, yaw, pitch, "scenario_runner_legacy_direct_camera");
    }

    private static void applyV7Camera(
            Minecraft client, long tick, float aimYaw, float aimPitch) {
        if (isH16ContractBenchmark()
                && SCENARIO.equals("attack_miss_no_place")
                && tick >= placementBreakTick() - 1L
                && tick <= placementBreakTick() + 2L) {
            setCamera(client, aimYaw + 35.0F, aimPitch,
                    "scenario_runner_h16_center_ray_miss");
            return;
        }
        if (isH16ContractBenchmark()
                && SCENARIO.equals("correct_tool_break_invalid_place")
                && tick >= placementUseTick() - 1L
                && tick <= placementUseTick()) {
            setCamera(client, aimYaw - 35.0F, aimPitch,
                    "scenario_runner_h16_invalid_place_ray");
            return;
        }
        if (isMultiviewCalibration()) {
            int anchorIndex = (int) Math.min(
                    MULTIVIEW_CALIBRATION_YAW_OFFSETS_DEG.length - 1,
                    tick / MULTIVIEW_CALIBRATION_HOLD_TICKS);
            setCamera(client, aimYaw + MULTIVIEW_CALIBRATION_YAW_OFFSETS_DEG[anchorIndex],
                    aimPitch, "scenario_runner_p13e_multiview_calibration");
            return;
        }
        if (SCENARIO.equals("destroyed_calibration")) {
            setCamera(client, aimYaw, aimPitch, "scenario_runner_v7_direct_camera");
            return;
        }
        if (isH12ReferenceEvaluationPlacement()) {
            applyH12ReferenceEvaluationCamera(client, tick, aimYaw, aimPitch);
            return;
        }
        if (isH15BoundaryResidualPlacement()) {
            applyH15BoundaryResidualCamera(client, tick, aimYaw, aimPitch);
            return;
        }
        if (isH11GroundPlacement()) {
            applyH11GroundCamera(client, tick, aimYaw, aimPitch);
            return;
        }
        if (isPlacementProtocol()
                && (SCENARIO.equals("correct_tool_break_place")
                || SCENARIO.equals("correct_tool_break_no_inventory")
                || SCENARIO.equals("no_inventory_place"))
                && tick >= placementUseTick() - 2L && tick <= placementUseTick()) {
            // The center ray targets the top face of TARGET.below(), so normal
            // Minecraft placement restores exactly TARGET rather than relying
            // on a synthetic click or a proxy object.
            Vec3 eye = client.player.getEyePosition();
            double dx = TARGET.getX() + 0.5 - eye.x;
            double dy = TARGET.getY() - eye.y;
            double dz = TARGET.getZ() + 0.5 - eye.z;
            setCamera(client,
                    (float) Math.toDegrees(Math.atan2(-dx, dz)),
                    (float) Math.toDegrees(Math.atan2(-dy, Math.sqrt(dx * dx + dz * dz))),
                    "scenario_runner_h9_center_ray_place");
            return;
        }
        float direction = TRAJECTORY_DIRECTION.equals("right") ? 1.0F : -1.0F;
        float awayYaw = aimYaw + direction * 105.0F;
        float awayPitch = aimPitch + 4.0F;
        float revisitYaw = aimYaw + direction * 12.0F;
        float revisitPitch = aimPitch + 4.0F;
        float yaw;
        float pitch;
        if (tick < 40L) {
            yaw = aimYaw;
            pitch = aimPitch;
        } else if (tick < 80L) {
            float alpha = (float) (tick - 40L) / 40.0F;
            yaw = lerp(aimYaw, awayYaw, smoothStep(alpha));
            pitch = lerp(aimPitch, awayPitch, smoothStep(alpha));
        } else if (tick < 100L) {
            yaw = awayYaw;
            pitch = awayPitch;
        } else if (tick < 140L) {
            float alpha = (float) (tick - 100L) / 40.0F;
            yaw = lerp(awayYaw, aimYaw, smoothStep(alpha));
            pitch = lerp(awayPitch, aimPitch, smoothStep(alpha));
        } else if (tick < 180L) {
            yaw = aimYaw;
            pitch = aimPitch;
        } else if (tick < 220L) {
            float alpha = (float) (tick - 180L) / 40.0F;
            yaw = lerp(aimYaw, awayYaw, smoothStep(alpha));
            pitch = lerp(aimPitch, awayPitch, smoothStep(alpha));
        } else if (tick < 240L) {
            yaw = awayYaw;
            pitch = awayPitch;
        } else if (tick < 280L) {
            float alpha = (float) (tick - 240L) / 40.0F;
            yaw = lerp(awayYaw, revisitYaw, smoothStep(alpha));
            pitch = lerp(awayPitch, revisitPitch, smoothStep(alpha));
        } else {
            yaw = revisitYaw;
            pitch = revisitPitch;
        }
        setCamera(client, yaw, pitch, "scenario_runner_v7_direct_camera");
    }

    /**
     * H12 records two independent but world-identical camera schedules.  The
     * reference role supplies immutable yaw anchors; the evaluation role uses
     * interleaved yaw positions and is never eligible for the reference bank.
     * Both schedules return to the exact centre before the real break/place
     * ticks and leave at least 48 stationary ticks after either event.
     */
    private static void applyH12ReferenceEvaluationCamera(
            Minecraft client, long tick, float aimYaw, float aimPitch) {
        if (SCENARIO.equals("correct_tool_break_place")
                && tick >= placementUseTick() - 2L && tick <= placementUseTick()) {
            Vec3 eye = client.player.getEyePosition();
            double dx = TARGET.getX() + 0.5 - eye.x;
            double dy = TARGET.getY() - eye.y;
            double dz = TARGET.getZ() + 0.5 - eye.z;
            setCamera(client,
                    (float) Math.toDegrees(Math.atan2(-dx, dz)),
                    (float) Math.toDegrees(Math.atan2(-dy, Math.sqrt(dx * dx + dz * dz))),
                    "scenario_runner_h12_center_ray_place");
            return;
        }
        float[] offsets = CAPTURE_ROLE.equals("reference")
                ? new float[] {-12.0F, -6.0F, 0.0F, 6.0F, 12.0F}
                : new float[] {-9.0F, -3.0F, 3.0F, 9.0F};
        // These starts produce hold midpoints at 28/42/... (v0),
        // 182/196/... (v1), and 364/378/... (v2), all aligned with the
        // two-tick RGB cadence and the opt-in 14-tick surface-ROI schedule.
        float yaw = h12AnchorSweepYaw(tick, 22L, aimYaw, offsets);
        if (tick >= 176L) {
            yaw = h12AnchorSweepYaw(tick, 176L, aimYaw, offsets);
        }
        if (tick >= 358L) {
            yaw = h12AnchorSweepYaw(tick, 358L, aimYaw, offsets);
        }
        setCamera(client, yaw, aimPitch,
                "scenario_runner_h12_" + CAPTURE_ROLE + "_interleaved_multiview");
    }

    /**
     * H15 Train records source and interleaved query yaws in one Train-only
     * session. H15 Dev retains H12's separated reference/evaluation schedule.
     * Every post-event sweep begins at least 48 ticks after the authoritative
     * interaction and returns to the centre before the next interaction.
     */
    private static void applyH15BoundaryResidualCamera(
            Minecraft client, long tick, float aimYaw, float aimPitch) {
        if (SCENARIO.equals("correct_tool_break_place")
                && tick >= placementUseTick() - 2L && tick <= placementUseTick()) {
            Vec3 eye = client.player.getEyePosition();
            double dx = TARGET.getX() + 0.5 - eye.x;
            double dy = TARGET.getY() - eye.y;
            double dz = TARGET.getZ() + 0.5 - eye.z;
            setCamera(client,
                    (float) Math.toDegrees(Math.atan2(-dx, dz)),
                    (float) Math.toDegrees(Math.atan2(-dy, Math.sqrt(dx * dx + dz * dz))),
                    "scenario_runner_h15_center_ray_place");
            return;
        }
        final float[] offsets;
        final long firstStart;
        final long secondStart;
        final long thirdStart;
        if (CAPTURE_ROLE.equals("train")) {
            offsets = new float[] {
                    -12.0F, -9.0F, -6.0F, -3.0F, 0.0F,
                    3.0F, 6.0F, 9.0F, 12.0F};
            firstStart = 22L;
            // Keep H15's v1 hold midpoints on the 14-tick CPU surface-ROI
            // cadence: 246 + 6 + 14k = 252 + 14k.  The prior 240 start
            // yielded 246 + 14k and therefore omitted every v1 anchor label.
            secondStart = 246L;
            thirdStart = 470L;
        } else {
            offsets = CAPTURE_ROLE.equals("reference")
                    ? new float[] {-12.0F, -6.0F, 0.0F, 6.0F, 12.0F}
                    : new float[] {-9.0F, -3.0F, 3.0F, 9.0F};
            firstStart = 22L;
            secondStart = 176L;
            thirdStart = 358L;
        }
        float yaw = h12AnchorSweepYaw(tick, firstStart, aimYaw, offsets);
        if (tick >= secondStart) {
            yaw = h12AnchorSweepYaw(tick, secondStart, aimYaw, offsets);
        }
        if (tick >= thirdStart) {
            yaw = h12AnchorSweepYaw(tick, thirdStart, aimYaw, offsets);
        }
        setCamera(client, yaw, aimPitch,
                "scenario_runner_h15_" + CAPTURE_ROLE + "_boundary_residual");
    }

    private static float h12AnchorSweepYaw(
            long tick, long start, float aimYaw, float[] offsets) {
        if (tick < start) {
            return aimYaw;
        }
        long relative = tick - start;
        int index = (int) (relative / 14L);
        int within = (int) (relative % 14L);
        if (index >= offsets.length) {
            long after = relative - (long) offsets.length * 14L;
            if (after < 12L) {
                return lerp(aimYaw + offsets[offsets.length - 1], aimYaw,
                        smoothStep((float) after / 12.0F));
            }
            return aimYaw;
        }
        if (within < 12) {
            return aimYaw + offsets[index];
        }
        float next = index + 1 < offsets.length ? offsets[index + 1] : 0.0F;
        return lerp(aimYaw + offsets[index], aimYaw + next,
                smoothStep((float) (within - 12) / 2.0F));
    }

    /**
     * H11 keeps the target in overlapping views.  It is not a substitute for
     * the historical 105 degree revisit experiment: it isolates short causal
     * rollout quality before a frozen OASIS is asked to solve off-screen memory.
     */
    private static void applyH11GroundCamera(
            Minecraft client, long tick, float aimYaw, float aimPitch) {
        if ((SCENARIO.equals("correct_tool_break_place")
                || SCENARIO.equals("correct_tool_break_no_inventory"))
                && tick >= placementUseTick() - 2L && tick <= placementUseTick()) {
            Vec3 eye = client.player.getEyePosition();
            double dx = TARGET.getX() + 0.5 - eye.x;
            double dy = TARGET.getY() - eye.y;
            double dz = TARGET.getZ() + 0.5 - eye.z;
            setCamera(client,
                    (float) Math.toDegrees(Math.atan2(-dx, dz)),
                    (float) Math.toDegrees(Math.atan2(-dy, Math.sqrt(dx * dx + dz * dz))),
                    "scenario_runner_h11_center_ray_place");
            return;
        }
        float direction = TRAJECTORY_DIRECTION.equals("right") ? 1.0F : -1.0F;
        float turnedYaw = aimYaw + direction * 12.0F;
        float yaw = aimYaw;
        if ((tick >= 40L && tick < 56L)
                || (tick >= 176L && tick < 192L)
                || (tick >= 244L && tick < 260L)) {
            float start = tick >= 244L ? 244.0F : (tick >= 176L ? 176.0F : 40.0F);
            yaw = lerp(aimYaw, turnedYaw, smoothStep((tick - start) / 16.0F));
        } else if ((tick >= 56L && tick < 72L)
                || (tick >= 192L && tick < 208L)
                || (tick >= 260L && tick < 276L)) {
            float start = tick >= 260L ? 260.0F : (tick >= 192L ? 192.0F : 56.0F);
            yaw = lerp(turnedYaw, aimYaw, smoothStep((tick - start) / 16.0F));
        }
        setCamera(client, yaw, aimPitch, "scenario_runner_h11_small_turn");
    }

    private static void setCamera(Minecraft client, float yaw, float pitch, String source) {
        float priorYaw = client.player.getYRot();
        float priorPitch = client.player.getXRot();
        client.player.setYRot(yaw);
        client.player.setXRot(pitch);
        cameraCommand = new CameraCommand(
                source,
                Mth.wrapDegrees(yaw - priorYaw),
                pitch - priorPitch);
    }

    record CameraCommand(String source, float yawDeltaDeg, float pitchDeltaDeg) {
        static CameraCommand none() {
            return new CameraCommand("none", 0.0F, 0.0F);
        }
    }

    private static float smoothStep(float value) {
        return value * value * (3.0F - 2.0F * value);
    }

    private static float lerp(float start, float end, float alpha) {
        return start + (end - start) * alpha;
    }
}
