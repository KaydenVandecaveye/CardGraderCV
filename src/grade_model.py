"""GradeNet: predicts a PSA grade from 8 corner crops and the 2 flattened card images.

Two pretrained ResNet-18 backbones:
  - corner branch: one network shared by all 8 corners (each corner is mirrored to look
    like a top-left corner first), pooled with mean + max so the worst corner can drive
    the prediction
  - card branch: one network shared by the front and back card images, which carry
    centering, edge and surface information
Their features are concatenated and a small MLP head outputs one score + 9 ordinal threshold logits.
"""

import torch
import math
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18
import torch.nn.functional as F

from grade_data import NUM_CLASSES
NUM_THRESHOLDS = NUM_CLASSES - 1


def _inv_softplus(x):
    return math.log(math.expm1(x))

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
            nn.Linear(256, 1),
        )
        self.first_threshold = nn.Parameter(torch.tensor(2.0))
        self.gaps = nn.Parameter(torch.full((NUM_THRESHOLDS - 1,), _inv_softplus(0.5)))

    def thresholds(self):
        drops = torch.cumsum(F.softplus(self.gaps), dim=0)
        return torch.cat([self.first_threshold[None], self.first_threshold - drops])

    def forward(self, corners, cards):
        # corners: [B, 8, 3, 224, 224]   cards: [B, 2, 3, 320, 224]
        B, K = corners.shape[:2]
        cf = self.corner_net(corners.flatten(0, 1)).view(B, K, -1)
        corner_feat = torch.cat([cf.mean(dim=1), cf.amax(dim=1)], dim=1)       # [B, 1024]
        card_feat = self.card_net(cards.flatten(0, 1)).view(B, -1)             # [B, 1024]
        score = self.head(torch.cat([corner_feat, card_feat], dim=1))   # [B, 1]
        return score + self.thresholds()                                  # [B, 9]

    def param_groups(self, backbone_lr, head_lr):
        backbone = list(self.corner_net.parameters()) + list(self.card_net.parameters())
        return [{"params": backbone, "lr": backbone_lr},
                {"params": self.head.parameters(), "lr": head_lr},
                {"params": [self.first_threshold, self.gaps],
                "lr": head_lr * 10, "weight_decay": 0.0}]
    
def ordinal_targets(y):
    """label 0..9 -> [B, 9]; entry k is 1 if grade > k+1."""
    return (y[:, None] > torch.arange(NUM_THRESHOLDS, device=y.device)[None]).float()

def decode(logits):
    """Predicted label 0..9 = how many thresholds the card passed."""
    return (logits > 0).sum(1)

def ordinal_loss(logits, y, class_w):
    per_sample = F.binary_cross_entropy_with_logits(
        logits.float(), ordinal_targets(y), reduction="none").mean(1)
    w = class_w[y]
    return (per_sample * w).sum() / w.sum()

def grade_probs(logits, temperature=1.0):
    """[B, 9] logits -> [B, 10] P(grade = k+1)."""
    cum = torch.sigmoid(logits.float() / temperature)     # P(> k)
    ones, zeros = torch.ones_like(cum[:, :1]), torch.zeros_like(cum[:, :1])
    return torch.cat([ones, cum], 1) - torch.cat([cum, zeros], 1)

def confidence(logits, temperature=1.0):
    probs = grade_probs(logits, temperature)
    pred = decode(logits)
    grades = torch.arange(NUM_CLASSES, device=probs.device)
    p_exact = probs.gather(1, pred[:, None]).squeeze(1)
    near = (grades[None] - pred[:, None]).abs() <= 1
    p_within1 = (probs * near).sum(1)
    mean = (probs * grades).sum(1)
    std = (probs * (grades - mean[:, None]) ** 2).sum(1).sqrt()
    return {"pred": pred + 1, "p_exact": p_exact, "p_within1": p_within1,
            "expected": mean + 1, "std": std}
