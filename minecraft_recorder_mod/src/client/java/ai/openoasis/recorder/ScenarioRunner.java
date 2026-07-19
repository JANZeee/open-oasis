package ai.openoasis.recorder;

import net.minecraft.client.Minecraft;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.Relative;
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
    static final String SCENARIO = System.getProperty("oasis.recorder.scenario", "");
    static final int VARIANT = Integer.getInteger("oasis.recorder.scenario_variant", 0);
    static final int ARENA_VARIANT = Integer.getInteger("oasis.recorder.arena_variant", 0);
    static final int LAYOUT_VARIANT = Integer.getInteger(
            "oasis.recorder.layout_variant", -1);
    static final String GROUP_ID = System.getProperty("oasis.recorder.group_id", "legacy");
    static final String SCENE_ID = System.getProperty("oasis.recorder.scene_id", "legacy");
    static final long SCENE_SEED = Long.getLong("oasis.recorder.scene_seed", 0L);
    static final String BLUEPRINT_SHA256 = System.getProperty(
            "oasis.recorder.blueprint_sha256", "legacy");
    static final String SCENE_CONTRACT_SHA256 = System.getProperty(
            "oasis.recorder.scene_contract_sha256", "legacy");
    static final double TARGET_EYE_DISTANCE = Double.parseDouble(System.getProperty(
            "oasis.recorder.target_eye_distance", "NaN"));
    static final String TARGET_BLOCK_ID = System.getProperty(
            "oasis.recorder.target_block_id", "minecraft:grass_block");
    static final float REVISIT_YAW_OFFSET_DEG = Float.parseFloat(System.getProperty(
            "oasis.recorder.revisit_yaw_offset_deg", "0"));
    static final float REVISIT_PITCH_OFFSET_DEG = Float.parseFloat(System.getProperty(
            "oasis.recorder.revisit_pitch_offset_deg", "0"));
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

    private ScenarioRunner() {
    }

    static boolean enabled() {
        return !SCENARIO.isBlank();
    }

    static void onStartTick(Minecraft client, long completedWorldTicks, long warmupTicks) {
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

        long tick = completedWorldTicks - warmupTicks;
        applyCamera(client, tick);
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

    private static void validateConfiguration() {
        if (!SCENARIO.equals("break_revisit") && !SCENARIO.equals("no_attack_revisit")
                && !SCENARIO.equals("attack_miss")) {
            throw new IllegalArgumentException("unknown controlled scenario: " + SCENARIO);
        }
        if (VARIANT < 0 || VARIANT > 3) {
            throw new IllegalArgumentException("scenario variant must be in [0, 3]");
        }
        if (ARENA_VARIANT < 0 || ARENA_VARIANT > 3) {
            throw new IllegalArgumentException("arena variant must be in [0, 3]");
        }
        if (LAYOUT_VARIANT < -1 || LAYOUT_VARIANT > 5) {
            throw new IllegalArgumentException("layout variant must be in [-1, 5]");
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
            if (!Double.isFinite(TARGET_EYE_DISTANCE)
                    || TARGET_EYE_DISTANCE < 1.5 || TARGET_EYE_DISTANCE > 3.5) {
                throw new IllegalArgumentException(
                        "v4 target eye distance must be finite and in [1.5, 3.5]");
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
            applyV4Arena(level);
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
        double footY = TARGET.getY() - 1.0;
        double eyeY = footY + player.getEyeHeight();
        double faceY = TARGET.getY() + 0.5;
        double vertical = faceY - eyeY;
        if (TARGET_EYE_DISTANCE <= Math.abs(vertical)) {
            throw new IllegalArgumentException(
                    "target eye distance is geometrically impossible");
        }
        double horizontal = Math.sqrt(
                TARGET_EYE_DISTANCE * TARGET_EYE_DISTANCE - vertical * vertical);
        double x = TARGET.getX() + 0.5;
        double z = TARGET.getZ() - horizontal;
        float pitch = (float) Math.toDegrees(Math.atan2(-vertical, horizontal));
        boolean teleported = player.teleportTo(
                server.overworld(), x, footY, z, Set.of(), 0.0F, pitch, false);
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
        client.player.setYRot(yaw);
        client.player.setXRot(pitch);
    }

    private static float smoothStep(float value) {
        return value * value * (3.0F - 2.0F * value);
    }

    private static float lerp(float start, float end, float alpha) {
        return start + (end - start) * alpha;
    }
}
