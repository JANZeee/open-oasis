package ai.openoasis.recorder;

import net.minecraft.client.Minecraft;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.item.ItemStack;
import net.minecraft.core.registries.BuiltInRegistries;

/** Input state sampled at START_CLIENT_TICK, before the resulting state is recorded. */
record InputSnapshot(
        long monotonicTimeNs,
        float startYawDeg,
        float startPitchDeg,
        String cameraCommandSource,
        float commandedYawDeltaDeg,
        float commandedPitchDeltaDeg,
        boolean inventory,
        boolean[] hotbar,
        boolean forward,
        boolean back,
        boolean left,
        boolean right,
        boolean jump,
        boolean sneak,
        boolean sprint,
        boolean swapHands,
        boolean attack,
        boolean use,
        boolean pickItem,
        boolean drop,
        boolean mouseGrabbed,
        int selectedHotbarSlot,
        String selectedItemId,
        int selectedItemCount) {

    InputSnapshot withAttack(boolean value) {
        return new InputSnapshot(
                monotonicTimeNs, startYawDeg, startPitchDeg,
                cameraCommandSource, commandedYawDeltaDeg, commandedPitchDeltaDeg,
                inventory, hotbar,
                forward, back, left, right, jump, sneak, sprint, swapHands,
                value, use, pickItem, drop, mouseGrabbed, selectedHotbarSlot,
                selectedItemId, selectedItemCount);
    }

    /**
     * Scripted placement is issued directly through the local game mode so
     * creative-mode key handling cannot create an additional uncontrolled
     * placement.  Preserve the deliberate use intent in the recorded action.
     */
    InputSnapshot withUse(boolean value) {
        return new InputSnapshot(
                monotonicTimeNs, startYawDeg, startPitchDeg,
                cameraCommandSource, commandedYawDeltaDeg, commandedPitchDeltaDeg,
                inventory, hotbar,
                forward, back, left, right, jump, sneak, sprint, swapHands,
                attack, value, pickItem, drop, mouseGrabbed, selectedHotbarSlot,
                selectedItemId, selectedItemCount);
    }

    static InputSnapshot capture(Minecraft client) {
        boolean[] hotbar = new boolean[9];
        for (int index = 0; index < hotbar.length; index++) {
            hotbar[index] = client.options.keyHotbarSlots[index].isDown();
        }
        Inventory inventory = client.player.getInventory();
        ItemStack selected = inventory.getSelectedItem();
        ScenarioRunner.CameraCommand cameraCommand = ScenarioRunner.cameraCommand();
        String itemId = selected.isEmpty() ? "minecraft:air"
                : BuiltInRegistries.ITEM.getKey(selected.getItem()).toString();
        return new InputSnapshot(
                System.nanoTime(),
                client.player.getYRot(),
                client.player.getXRot(),
                cameraCommand.source(),
                cameraCommand.yawDeltaDeg(),
                cameraCommand.pitchDeltaDeg(),
                client.options.keyInventory.isDown(),
                hotbar,
                client.options.keyUp.isDown(),
                client.options.keyDown.isDown(),
                client.options.keyLeft.isDown(),
                client.options.keyRight.isDown(),
                client.options.keyJump.isDown(),
                client.options.keyShift.isDown(),
                client.options.keySprint.isDown(),
                client.options.keySwapOffhand.isDown(),
                client.options.keyAttack.isDown(),
                client.options.keyUse.isDown(),
                client.options.keyPickItem.isDown(),
                client.options.keyDrop.isDown(),
                client.mouseHandler.isMouseGrabbed(),
                inventory.getSelectedSlot() + 1,
                itemId,
                selected.getCount());
    }
}
