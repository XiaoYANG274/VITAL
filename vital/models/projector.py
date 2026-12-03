import torch
import torch.nn as nn
import torch.nn.functional as F

from .factorizephys import FactorizePhysBackbone, load_encoder_weights


def _pool_temporal_tokens(embeds: torch.Tensor, num_tokens: int | None) -> torch.Tensor:
    if num_tokens is None or embeds.shape[1] == num_tokens:
        return embeds
    if num_tokens <= 0:
        raise ValueError(f"num_tokens must be positive, got {num_tokens}")
    return F.adaptive_avg_pool1d(embeds.transpose(1, 2), num_tokens).transpose(1, 2)


class PhysProjector(nn.Module):
    """FactorizePhys feature extractor plus projection to the VLM hidden size."""

    def __init__(
        self,
        encoder_ckpt: str,
        llm_dim: int = 2560,
        frames: int = 160,
        spatial_size: int = 4,
        hidden_dim: int = 1024,
        freeze_encoder: bool = True,
        device=None,
        num_tokens: int | None = None,
        toolbox_root: str | None = None,
    ):
        super().__init__()
        self.freeze_encoder = bool(freeze_encoder)
        self.num_tokens = int(num_tokens) if num_tokens is not None else None
        self.backbone = FactorizePhysBackbone(
            frames=frames, use_fsam=False, device=device, toolbox_root=toolbox_root
        )
        if encoder_ckpt:
            missing, unexpected = load_encoder_weights(
                self.backbone.model, encoder_ckpt, map_location=device or "cpu", strict=False
            )
            self.load_report = {"missing": list(missing), "unexpected": list(unexpected)}
        else:
            self.load_report = {"missing": [], "unexpected": [], "initialized": "random"}

        self.spatial_pool = nn.AdaptiveAvgPool3d((None, spatial_size, spatial_size))
        self.proj = nn.Sequential(
            nn.Linear(16 * spatial_size * spatial_size, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, llm_dim),
        )
        for param in self.backbone.parameters():
            param.requires_grad = False
        if not self.freeze_encoder:
            for module in (self.backbone.norm, self.backbone.feature_extractor):
                for param in module.parameters():
                    param.requires_grad = True

    def load_projector(self, proj_path: str, map_location="cpu"):
        self.proj.load_state_dict(torch.load(proj_path, map_location=map_location))

    def forward(self, video: torch.Tensor):
        if self.freeze_encoder:
            with torch.no_grad():
                feats = self._extract_features(video)
        else:
            feats = self._extract_features(video)
        batch, channels, t_prime, height, width = feats.shape
        feats = feats.permute(0, 2, 1, 3, 4).reshape(batch, t_prime, channels * height * width)
        return _pool_temporal_tokens(self.proj(feats), self.num_tokens)

    def _extract_features(self, video: torch.Tensor):
        x = torch.diff(video, dim=2)
        x = self.backbone.norm(x)
        feats = self.backbone.feature_extractor(x)
        return self.spatial_pool(feats)


class AuxiliaryHRHead(nn.Module):
    """Auxiliary head used to preserve HR information in physiology tokens."""
    def __init__(self, llm_dim: int = 2560):
        super().__init__()
        self.temporal_net = nn.Sequential(
            nn.Conv1d(llm_dim, 256, kernel_size=5, padding=2),
            nn.BatchNorm1d(256),
            nn.GELU(),
            nn.Conv1d(256, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(64, 1)

    def forward(self, video_embeds: torch.Tensor):
        x = video_embeds.permute(0, 2, 1)
        x = self.temporal_net(x).squeeze(-1)
        return self.fc(x).squeeze(-1)
