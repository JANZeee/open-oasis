"""Small structured-state transition probe; intentionally independent of OASIS."""
import torch
from torch import nn
import torch.nn.functional as F


class TinyStateModel(nn.Module):
    def __init__(self, num_blocks=6, num_tools=4, action_dim=25):
        super().__init__()
        self.block_embedding = nn.Embedding(num_blocks, 4)
        # This probe should test conditioning/alignment, not spend M2 CPU time on
        # dense 3-D convolutions. Global voxel embedding + screen/center semantic
        # histograms retain the state and ray-hit evidence relevant to this task.
        feature_dim = 4 + (1 + num_blocks + num_blocks) + action_dim + 6 + \
            num_tools + num_blocks + 2
        self.fusion = nn.Sequential(
            nn.Linear(feature_dim, 64), nn.SiLU(),
            nn.Linear(64, 32), nn.SiLU(),
        )
        self.absent_head = nn.Linear(32, 1)
        self.progress_head = nn.Linear(32, 1)

    def forward(self, batch):
        voxel = batch["voxel"].long()
        v = self.block_embedding(voxel).mean(dim=(1, 2, 3))
        depth = batch["depth"].float()
        semantic = batch["semantic"].long()
        cy, cx = semantic.shape[-2] // 2, semantic.shape[-1] // 2
        center_depth = depth[:, :, cy, cx]
        center_semantic = F.one_hot(semantic[:, cy, cx], 6).float()
        semantic_hist = F.one_hot(semantic, 6).float().mean(dim=(1, 2))
        screen = torch.cat([center_depth, center_semantic, semantic_hist], dim=1)
        camera = batch["camera"].float()
        scale = camera.new_tensor([10.0, 10.0, 20.0, 180.0, 90.0, 90.0])
        camera = camera / scale
        tool = F.one_hot(batch["selected_tool"].long(), 4).float()
        target_block = F.one_hot(batch["target_block"].long(), 6).float()
        state = torch.stack([batch["target_present"].float(),
                             batch["break_progress"].float()], dim=1)
        x = torch.cat([v, screen, batch["action"].float(), camera,
                       tool, target_block, state], dim=1)
        h = self.fusion(x)
        return {
            "absent_logit": self.absent_head(h).squeeze(1),
            "progress": torch.sigmoid(self.progress_head(h).squeeze(1)),
        }
