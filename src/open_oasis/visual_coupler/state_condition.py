"""Low-cost, zero-gated structured-state conditioning for the Oasis DiT."""
import torch
from torch import nn
from open_oasis.state_spine.state import (
    BRIDGE_STATE_SCHEMA_VERSION,
    bridge_state_vector,
)


class GatedStateConditionAdapter(nn.Module):
    """Map per-frame state vectors into the existing DiT condition stream.

    The scalar gate is exactly zero at initialization. Consequently, installing
    the adapter cannot change model output before training, while gradients can
    still learn both the gate and projection weights later.
    """

    def __init__(self, state_dim, hidden_size, bottleneck=128):
        super().__init__()
        self.state_dim = int(state_dim)
        self.hidden_size = int(hidden_size)
        self.net = nn.Sequential(
            nn.LayerNorm(state_dim),
            nn.Linear(state_dim, bottleneck), nn.SiLU(),
            nn.Linear(bottleneck, hidden_size),
        )
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, state):
        if state.shape[-1] != self.state_dim:
            raise ValueError(f"expected state dim {self.state_dim}, got {state.shape[-1]}")
        return torch.tanh(self.gate) * self.net(state)


def save_adapter_checkpoint(path, adapter, schema_version=BRIDGE_STATE_SCHEMA_VERSION):
    torch.save({
        "format": "oasis_state_adapter_v1",
        "schema_version": int(schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "bottleneck": adapter.net[1].out_features,
        "state_dict": adapter.state_dict(),
    }, path)


def load_adapter_checkpoint(path, adapter, expected_schema_version=BRIDGE_STATE_SCHEMA_VERSION):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    required = {"format", "schema_version", "state_dim", "hidden_size", "bottleneck",
                "state_dict"}
    if not isinstance(payload, dict) or set(payload) != required:
        raise ValueError("invalid adapter checkpoint structure")
    expected = {
        "format": "oasis_state_adapter_v1",
        "schema_version": int(expected_schema_version),
        "state_dim": adapter.state_dim,
        "hidden_size": adapter.hidden_size,
        "bottleneck": adapter.net[1].out_features,
    }
    for key, value in expected.items():
        if payload[key] != value:
            raise ValueError(f"adapter checkpoint {key} mismatch: {payload[key]} != {value}")
    adapter.load_state_dict(payload["state_dict"], strict=True)
    return payload
