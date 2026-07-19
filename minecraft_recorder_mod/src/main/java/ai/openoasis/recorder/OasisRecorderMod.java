package ai.openoasis.recorder;

import net.fabricmc.api.ModInitializer;

/** Common entrypoint kept intentionally side-effect free. */
public final class OasisRecorderMod implements ModInitializer {
    @Override
    public void onInitialize() {
        // All capture behavior is client-only and opt-in.
    }
}
