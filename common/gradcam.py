"""Grad-CAM (Selvaraju et al. 2017): which image regions drive the pneumonia score.

For the feature map A (channels k) of `model.features` and the logit z:
    alpha_k = mean over pixels of dz/dA_k,     CAM = ReLU(sum_k alpha_k * A_k)
For a network ending in global average pooling + one linear layer (all our models), this equals
CheXNet's class activation map up to a constant, so it also serves as the CheXNet heatmap.
"""
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, layer=None):
        self.model = model
        layer = layer if layer is not None else model.features
        self._acts = None
        self._grads = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._acts = output
        output.register_hook(lambda g: setattr(self, "_grads", g))

    def __call__(self, x: torch.Tensor):
        """Return (cams [N, H, W] scaled to 0..1, pneumonia probabilities [N])."""
        self.model.eval()
        with torch.enable_grad():
            logits = self.model(x).squeeze(1)
            self.model.zero_grad(set_to_none=True)
            logits.sum().backward()
        weights = self._grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self._acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)
        flat = cam.flatten(1)
        lo, hi = flat.min(1)[0][:, None, None], flat.max(1)[0][:, None, None]
        cam = (cam - lo) / (hi - lo + 1e-8)
        return cam.detach().cpu(), torch.sigmoid(logits).detach().cpu()

    def remove(self):
        self._handle.remove()


def show_gradcam(images, cams, labels, probs, mean, std, ncols=6, title=None):
    """Overlay heatmaps on the (de-normalised) X-rays. Returns the matplotlib figure."""
    import matplotlib.pyplot as plt

    n = len(images)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.6 * ncols, 2.9 * nrows), squeeze=False)
    mean, std = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    for ax in axes.flat:
        ax.axis("off")
    for ax, img, cam, y, p in zip(axes.flat, images, cams, labels, probs):
        ax.imshow((img.cpu() * std + mean).clamp(0, 1).permute(1, 2, 0))
        ax.imshow(cam, cmap="jet", alpha=0.35)
        truth = ["NORMAL", "PNEUMONIA"][int(y)]
        ok = (p >= 0.5) == bool(y)
        ax.set_title(f"{truth}\np={p:.2f} {'ok' if ok else 'WRONG'}", fontsize=8, color="black" if ok else "red")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def gradcam_examples(model, records, probs, img_size=224, n_per_group=3, device=None, title=None):
    """Heatmaps for n test images from each outcome: true positive, true negative, false positive
    (normal called pneumonia) and false negative (missed pneumonia). `probs` must be in the same
    order as `records` (as saved by common.experiment)."""
    from .data import IMAGENET_MEAN, IMAGENET_STD, ChestXrayDataset, get_transforms

    device = device or next(model.parameters()).device
    probs = np.asarray(probs)
    labels = np.array([r["label"] for r in records])
    pred = probs >= 0.5
    groups = [(labels == 1) & pred, (labels == 0) & ~pred, (labels == 0) & pred, (labels == 1) & ~pred]
    idx = [i for mask in groups for i in np.flatnonzero(mask)[:n_per_group]]
    ds = ChestXrayDataset([records[i] for i in idx], get_transforms(img_size, train=False))
    x = torch.stack([ds[i][0] for i in range(len(ds))]).to(device)
    cam = GradCAM(model)
    cams, p = cam(x)
    cam.remove()
    return show_gradcam(x, cams, labels[idx], p.numpy(), IMAGENET_MEAN, IMAGENET_STD,
                        ncols=n_per_group * 2, title=title)
