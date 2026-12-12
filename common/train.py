"""Training and evaluation loop for fine-tuned CNNs with a single output logit (used by Papers 2, 3 and
the improvement). Paper 1 trains only a linear layer on cached features and has its own short loop.

Model selection follows CheXNet: keep the weights with the lowest *validation* loss. The test set is
never looked at during training.
"""
import copy
import time

import torch

from .metrics import binary_metrics


def _amp_enabled(device: torch.device) -> bool:
    return device.type == "cuda"


@torch.no_grad()
def predict(model, loader, device, loss_fn=None):
    """Return (labels, probabilities, mean loss or None) over a loader."""
    model.eval()
    labels, probs, total_loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=_amp_enabled(device)):
            logits = model(x).squeeze(1).float()
        if loss_fn is not None:
            total_loss += loss_fn(logits, y.float()).item() * len(y)
            n += len(y)
        labels.append(y.cpu())
        probs.append(torch.sigmoid(logits).cpu())
    mean_loss = total_loss / n if loss_fn is not None and n else None
    return torch.cat(labels).numpy(), torch.cat(probs).numpy(), mean_loss


def fit(model, loaders, loss_fn, optimizer, device, epochs: int, scheduler=None,
        early_stop_patience: int | None = None, log=print):
    """Train on loaders["train"], select on loaders["val"] by lowest validation loss.

    scheduler: e.g. ReduceLROnPlateau(optimizer, factor=0.1, patience=0) as in CheXNet
    (stepped with the validation loss each epoch).
    Returns (history, best_epoch). The model is left holding the best weights.
    """
    model.to(device)
    scaler = torch.amp.GradScaler(device.type, enabled=_amp_enabled(device))
    history, best_loss, best_state, best_epoch, bad_epochs = [], float("inf"), None, 0, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, n = 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=_amp_enabled(device)):
                logits = model(x).squeeze(1).float()
            loss = loss_fn(logits, y.float())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(y)
            n += len(y)

        y_val, p_val, val_loss = predict(model, loaders["val"], device, loss_fn)
        val = binary_metrics(y_val, p_val)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()

        history.append({"epoch": epoch, "train_loss": train_loss / n, "val_loss": val_loss,
                        "val_auc": val["auc"], "val_accuracy": val["accuracy"],
                        "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0})
        log(f"epoch {epoch:3d} | train {train_loss / n:.4f} | val {val_loss:.4f} | "
            f"val AUC {val['auc']:.4f} | val acc {val['accuracy']:.4f} | {time.time() - t0:.0f}s")

        if val_loss < best_loss:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1
            if early_stop_patience is not None and bad_epochs >= early_stop_patience:
                log(f"early stop: no val improvement for {bad_epochs} epochs")
                break

    model.load_state_dict(best_state)
    return history, best_epoch
