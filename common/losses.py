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


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al. 2017, "Focal Loss for Dense Object Detection"):

        L = -alpha * y * (1 - p)^gamma * log p  -  (1 - alpha) * (1 - y) * p^gamma * log(1 - p)

    The (1 - p_t)^gamma factor shrinks the loss of images the model already classifies confidently, so
    training concentrates on hard ones. alpha is set exactly like CheXNet's class weights,
    alpha = |N| / (|P| + |N|), so with gamma = 0 this *is* WeightedBCE and the only difference between
    the two losses in our ablation is the focusing term. gamma = 2 is the paper's default.
    """

    def __init__(self, n_neg: int, n_pos: int, gamma: float = 2.0):
        super().__init__()
        total = n_neg + n_pos
        self.w_pos = n_neg / total
        self.w_neg = n_pos / total
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        log_p, log_not_p = F.logsigmoid(logits), F.logsigmoid(-logits)
        p = log_p.exp()
        loss = -(self.w_pos * targets * (1 - p) ** self.gamma * log_p
                 + self.w_neg * (1 - targets) * p ** self.gamma * log_not_p)
        return loss.mean()
