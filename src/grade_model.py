"""GradeNet: predicts a PSA grade from 8 corner crops and the 2 flattened card images.

Two pretrained ResNet-18 backbones:
  - corner branch: one network shared by all 8 corners (each corner is mirrored to look
    like a top-left corner first), pooled with mean + max so the worst corner can drive
    the prediction
  - card branch: one network shared by the front and back card images, which carry
    centering, edge and surface information
Their features are concatenated and a small MLP head outputs 10 grade logits.
"""

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from grade_data import NUM_CLASSES


def _backbone(pretrained):
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Identity()          # 512-d features
    return net


class GradeNet(nn.Module):
    feat_dim = 512

    def __init__(self, pretrained=True, dropout=0.3):
        super().__init__()
        self.corner_net = _backbone(pretrained)
        self.card_net = _backbone(pretrained)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(4 * self.feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES),
        )

    def forward(self, corners, cards):
        # corners: [B, 8, 3, 224, 224]   cards: [B, 2, 3, 320, 224]
        B, K = corners.shape[:2]
        cf = self.corner_net(corners.flatten(0, 1)).view(B, K, -1)
        corner_feat = torch.cat([cf.mean(dim=1), cf.amax(dim=1)], dim=1)       # [B, 1024]
        card_feat = self.card_net(cards.flatten(0, 1)).view(B, -1)             # [B, 1024]
        return self.head(torch.cat([corner_feat, card_feat], dim=1))

    def param_groups(self, backbone_lr, head_lr):
        backbone = list(self.corner_net.parameters()) + list(self.card_net.parameters())
        return [{"params": backbone, "lr": backbone_lr},
                {"params": self.head.parameters(), "lr": head_lr}]
