"""Loss functions. Every model outputs one logit z per image; y = 1 means pneumonia."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCE(nn.Module):
    """CheXNet's weighted binary cross-entropy (Rajpurkar et al. 2017, Sec. 2.1):

        L = -w+ * y * log p(Y=1|X) - w- * (1 - y) * log p(Y=0|X)
        w+ = |N| / (|P| + |N|),  w- = |P| / (|P| + |N|)

    so the rarer class gets the larger weight. Computed with logsigmoid for numerical stability.
    """

    def __init__(self, n_neg: int, n_pos: int):
        super().__init__()
        total = n_neg + n_pos
        self.w_pos = n_neg / total
        self.w_neg = n_pos / total

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        loss = -(self.w_pos * targets * F.logsigmoid(logits)
                 + self.w_neg * (1 - targets) * F.logsigmoid(-logits))
        return loss.mean()
