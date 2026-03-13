import os
import torch
import torch.nn as nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



def compute_metrics(conf_matrix):
    num_classes = conf_matrix.shape[0]
    tp = conf_matrix.diag()
    fp = conf_matrix.sum(0) - tp
    fn = conf_matrix.sum(1) - tp

    pixel_acc = tp.sum().float() / conf_matrix.sum().float()

    iou = tp.float() / (tp + fp + fn).float().clamp(min=1e-6)
    f1  = 2 * tp.float() / (2 * tp + fp + fn).float().clamp(min=1e-6)

    # Only average over classes present in ground truth
    present = conf_matrix.sum(1) > 0
    mean_iou = iou[present].mean()
    mean_f1  = f1[present].mean()

    return {
        "pixel_acc": pixel_acc.item(),
        "iou":       iou.tolist(),
        "f1":        f1.tolist(),
        "mean_iou":  mean_iou.item(),
        "mean_f1":   mean_f1.item(),
    }


def update_conf_matrix(conf_matrix, preds, targets, num_classes):
    mask = (targets >= 0) & (targets < num_classes)
    idx  = num_classes * targets[mask] + preds[mask]
    conf_matrix += torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


class DiceCELoss(nn.Module):
    def __init__(self, class_weights=None, num_classes=3, smooth=1e-6):
        super().__init__()
        if class_weights is not None:
            w = torch.tensor(class_weights, dtype=torch.float32)
        else:
            w = torch.ones(num_classes, dtype=torch.float32) / num_classes
        self.register_buffer('class_weights', w)
        self.ce = nn.CrossEntropyLoss(weight=w)
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, targets):
        ce_loss = self.ce(logits, targets)

        probs  = logits.softmax(dim=1)                          # (B, C, H, W)
        onehot = torch.zeros_like(probs).scatter_(
            1, targets.unsqueeze(1), 1)                         # (B, C, H, W)
        dims   = (0, 2, 3)
        inter  = (probs * onehot).sum(dims)
        union  = probs.sum(dims) + onehot.sum(dims)
        dice_per_class = 1 - (2 * inter + self.smooth) / (union + self.smooth)  # (C,)
        dice_loss = (dice_per_class * self.class_weights).sum()

        return ce_loss + dice_loss


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total_loss = 0.0
    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * imgs.size(0)
    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion, num_classes=3):
    model.eval()
    total_loss  = 0.0
    conf_matrix = torch.zeros(num_classes, num_classes, dtype=torch.long)

    with torch.no_grad():
        for imgs, masks in loader:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            out  = model(imgs)
            loss = criterion(out, masks)
            total_loss += loss.item() * imgs.size(0)

            preds = out.argmax(dim=1)
            update_conf_matrix(conf_matrix, preds.cpu(), masks.cpu(), num_classes)

    avg_loss = total_loss / len(loader.dataset)
    metrics  = compute_metrics(conf_matrix)
    return avg_loss, metrics, conf_matrix
