import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    def __init__(self, smooth=1.0, bce_weight=0.5):
        super().__init__()
        self.smooth = smooth
        self.bce_weight = bce_weight

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        probs = torch.sigmoid(logits)

        probs = probs.flatten(1)
        targets = targets.flatten(1)

        intersection = (probs * targets).sum(dim=1)
        dice = (2 * intersection + self.smooth) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smooth
        )
        dice_loss = 1 - dice.mean()
        return self.bce_weight * bce + (1 - self.bce_weight) * dice_loss


@torch.no_grad()
def dice_score(logits, targets, threshold=0.5):
    predictions = (torch.sigmoid(logits) > threshold).float()
    predictions = predictions.flatten(1)
    targets = targets.flatten(1)

    intersection = (predictions * targets).sum(dim=1)
    return ((2 * intersection + 1.0) /
            (predictions.sum(dim=1) + targets.sum(dim=1) + 1.0)).mean().item()