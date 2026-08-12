package ai.openoasis.recorder;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.rendering.v1.level.LevelRenderEvents;
import net.minecraft.client.Minecraft;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;

/** Client-only entrypoint. Capture remains opt-in and local. */
public final class OasisRecorderClient implements ClientModInitializer {
    public static final String MOD_ID = "oasis_recorder";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);
    private static final boolean ENABLED = Boolean.getBoolean("oasis.recorder.enabled");
    private static final boolean SMOKE_LOOK_DOWN =
            Boolean.getBoolean("oasis.recorder.smoke_look_down");
    private static final boolean SMOKE_ATTACK =
            Boolean.getBoolean("oasis.recorder.smoke_attack");
    private static final long MAX_TICKS = Long.getLong("oasis.recorder.max_ticks", 0L);
    private static final long WARMUP_TICKS = Long.getLong("oasis.recorder.warmup_ticks", 40L);
    private static RecorderSession session;
    private static boolean failed;
    private static long worldTicksSeen;
    private static InputSnapshot pendingInput;

    @Override
    public void onInitializeClient() {
        LOGGER.info("OASIS Recorder loaded (capture enabled={})", ENABLED);
        if (!ENABLED) {
            return;
        }
        ClientTickEvents.START_CLIENT_TICK.register(OasisRecorderClient::onStartTick);
        ClientTickEvents.END_CLIENT_TICK.register(OasisRecorderClient::onEndTick);
        LevelRenderEvents.END_MAIN.register(context -> {
            Minecraft client = Minecraft.getInstance();
            if (session != null && client.level != null && client.player != null && !failed) {
                try {
                    session.recordFrame(client, context);
                } catch (IOException | RuntimeException error) {
                    failClosed("frame metadata write failed", error);
                }
            }
        });
        Runtime.getRuntime().addShutdownHook(new Thread(
                OasisRecorderClient::closeSession, "oasis-recorder-shutdown"));
    }

    private static void onStartTick(Minecraft client) {
        if (failed || client.level == null || client.player == null) {
            pendingInput = null;
            return;
        }
        try {
            ScenarioRunner.onStartTick(client, worldTicksSeen, WARMUP_TICKS);
        } catch (RuntimeException error) {
            failClosed("controlled scenario failed", error);
            client.stop();
            return;
        }
        if (worldTicksSeen < WARMUP_TICKS) {
            pendingInput = null;
            return;
        }
        if (SMOKE_ATTACK) {
            // Isolated development world only: one-tick attack pulse exercises
            // action capture, voxel mutation and tracked-object persistence.
            boolean pulse = worldTicksSeen == WARMUP_TICKS + 10;
            client.options.keyAttack.setDown(pulse);
            if (pulse && client.gameMode != null && client.hitResult != null
                    && client.hitResult.getType() == HitResult.Type.BLOCK
                    && client.hitResult instanceof BlockHitResult blockHit) {
                client.gameMode.startDestroyBlock(blockHit.getBlockPos(),
                        blockHit.getDirection());
            }
        }
        pendingInput = InputSnapshot.capture(client);
        if (ScenarioRunner.scriptedAttack()) {
            // V7 negative controls record an attack intent without letting the
            // vanilla creative-mode key path destroy the authoritative target.
            pendingInput = pendingInput.withAttack(true);
        }
        if (ScenarioRunner.scriptedUse()) {
            pendingInput = pendingInput.withUse(true);
        }
    }

    private static void onEndTick(Minecraft client) {
        if (failed) {
            return;
        }
        if (client.level == null || client.player == null) {
            closeSession();
            worldTicksSeen = 0;
            pendingInput = null;
            return;
        }
        worldTicksSeen++;
        if (SMOKE_LOOK_DOWN && worldTicksSeen == 1) {
            // Development smoke test only. Apply during warmup so the camera and
            // client hit result have settled before any sample is recorded.
            client.player.setXRot(60.0F);
        }
        if (worldTicksSeen <= WARMUP_TICKS) {
            return;
        }
        try {
            if (session == null) {
                session = RecorderSession.open(client);
                LOGGER.info("OASIS Recorder session started at {}", session.directory());
            }
            InputSnapshot input = pendingInput != null
                    ? pendingInput : InputSnapshot.capture(client);
            session.recordTick(client, input);
            pendingInput = null;
            if (MAX_TICKS > 0 && session.tickCount() >= MAX_TICKS) {
                LOGGER.info("OASIS Recorder smoke-test limit reached ({} ticks); stopping client",
                        MAX_TICKS);
                closeSession();
                client.stop();
            }
        } catch (IOException | RuntimeException error) {
            failClosed("tick metadata write failed", error);
        }
    }

    private static synchronized void failClosed(String message, Throwable error) {
        if (failed) {
            return;
        }
        failed = true;
        LOGGER.error("{}; capture disabled for this process", message, error);
        closeSession();
    }

    private static synchronized void closeSession() {
        if (session == null) {
            return;
        }
        try {
            session.close();
            LOGGER.info("OASIS Recorder session closed");
        } catch (IOException error) {
            LOGGER.error("failed to close OASIS Recorder session", error);
        } finally {
            session = null;
        }
    }
}
