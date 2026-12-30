import torch
from torch import nn
import numpy as np
import matplotlib.pyplot as plt
from spikingjelly.activation_based import functional
from pathlib import Path
import time
import torchvision.transforms.v2 as T


def adjust_logits(logits: np.ndarray, prior: np.ndarray, tau: float = 0.5, eps: float = 1e-6) -> np.ndarray:
    log_prior = np.log(np.clip(prior, eps, None))
    return logits - tau * log_prior


def evaluate_logit_adjustment(
    logits: np.ndarray,
    labels: np.ndarray,
    train_counts: np.ndarray,
    zero_ids=(16, 19, 34, 35, 37, 45, 47, 55, 57, 59, 60, 98),
    taus=(0.0, 0.25, 0.5, 0.75, 1.0),
):
    prior_train = train_counts / np.clip(train_counts.sum(), 1, None)
    base_probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    base_probs /= base_probs.sum(axis=1, keepdims=True)
    prior_pred = base_probs.mean(axis=0)
    num_classes = logits.shape[1]

    for mode, prior in [("train_prior", prior_train), ("test_pred_prior", prior_pred)]:
        print(f"\n=== Mode: {mode} ===")
        for tau in taus:
            preds = adjust_logits(logits, prior, tau=tau).argmax(axis=1)
            top1 = 100.0 * (preds == labels).mean()
            zero_left = sum(
                (preds[labels == c] == c).mean() == 0.0
                for c in zero_ids
                if (labels == c).any()
            )
            max_hub = int(np.bincount(preds, minlength=num_classes).max())
            print(
                f"  tau={tau:.2f} | Top-1={top1:.2f}% | "
                f"zero_classes_left={zero_left}/{len(zero_ids)} | max_col_sum={max_hub}"
            )


def evaluate_model(
    model,
    test_loader,
    device,
    num_classes,
    criterion=nn.CrossEntropyLoss(),
    class_names=None,
    plot_dir="evaluation_results",
    return_details=False,
    train_counts=None,
    save_logits=True,
):
    model.eval()
    print("Model loaded successfully!", flush=True)

    total_loss = 0.0
    correct = 0
    total = 0
    top5_correct = 0

    all_predictions = []
    all_labels = []
    all_confidences = []
    all_correctness = []
    all_logits = [] if save_logits else None
    batch_losses = []

    print("\nStarting evaluation...\n", flush=True)

    with torch.inference_mode():
        for batch_idx, batch in enumerate(test_loader):
            if batch is None:
                print(f"Batch [{batch_idx+1}/{len(test_loader)}] is empty. Skipping.", flush=True)
                continue

            clips, labels = (batch["video"], batch["label"]) if isinstance(batch, dict) else (batch[0], batch[1])
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # B,T,C,H,W -> T,B,C,H,W
            clips = clips.permute(1, 0, 2, 3, 4).contiguous()

            functional.reset_net(model)
            outputs = model(clips)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            if outputs.ndim == 3:
                outputs = outputs.mean(0)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = probabilities.max(dim=1)
            batch_size = labels.size(0)

            batch_correct = predicted.eq(labels)
            correct += batch_correct.sum().item()
            total += batch_size

            top5_predictions = probabilities.topk(min(5, num_classes), dim=1).indices
            top5_correct += top5_predictions.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

            total_loss += loss.item() * batch_size
            batch_losses.append(loss.item())

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_confidences.extend(confidence.cpu().numpy())
            all_correctness.extend(batch_correct.cpu().numpy())
            if save_logits:
                all_logits.append(outputs.cpu().numpy())

            if batch_idx % 10 == 0:
                current_acc = 100.0 * correct / total
                print(
                    f"Batch [{batch_idx+1}/{len(test_loader)}] | "
                    f"Loss: {loss.item():.4f} | "
                    f"Running Acc: {current_acc:.2f}%",
                    flush=True,
                )

    if total == 0:
        raise ValueError("The test_loader returned no samples.")

    test_loss = total_loss / total
    accuracy = 100.0 * correct / total
    top5_accuracy = 100.0 * top5_correct / total
    predictions = np.asarray(all_predictions)
    labels = np.asarray(all_labels)
    confidences = np.asarray(all_confidences)
    correctness = np.asarray(all_correctness, dtype=bool)
    logits = np.concatenate(all_logits, axis=0) if save_logits else None

    print("\n========== FINAL RESULTS ==========")
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Top-1 Acc:     {accuracy:.2f}%")
    print(f"Top-5 Acc:     {top5_accuracy:.2f}%")
    print("===================================\n", flush=True)

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names must contain num_classes entries.")

    # Confusion Matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, predictions), 1)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(16, 14))
    im = ax.imshow(cm_normalized, interpolation="nearest", cmap="Blues", vmin=0, vmax=1)
    ax.set_title("LoRaFB-SNet - Normalized Confusion Matrix", fontsize=17, fontweight="bold", pad=18)
    ax.set_xlabel("Predicted Class", fontsize=12)
    ax.set_ylabel("True Class", fontsize=12)
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)
    fig.colorbar(im, ax=ax, label="Normalized Frequency")
    plt.tight_layout()
    plt.savefig(plot_dir / "01_confusion_matrix.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Per-Class Accuracy
    class_accuracy = np.divide(
        np.diag(cm), row_sums.flatten(), out=np.full(num_classes, np.nan), where=row_sums.flatten() != 0
    ) * 100
    valid_classes = np.where(~np.isnan(class_accuracy))[0]
    sorted_classes = valid_classes[np.argsort(class_accuracy[valid_classes])]
    selected = np.concatenate([sorted_classes[:20], sorted_classes[-20:]])

    fig, ax = plt.subplots(figsize=(13, 12))
    values = class_accuracy[selected]
    names = [class_names[i] for i in selected]
    bars = ax.barh(names, values)
    ax.set_title("Per-Class Recognition Accuracy", fontsize=16, fontweight="bold")
    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 105)
    ax.grid(axis="x", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%", va="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(plot_dir / "02_per_class_accuracy.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Confidence Distribution
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(confidences[correctness], bins=30, alpha=0.65, density=True, label="Correct Predictions")
    ax.hist(confidences[~correctness], bins=30, alpha=0.65, density=True, label="Incorrect Predictions")
    ax.set_title("Prediction Confidence Distribution", fontsize=16, fontweight="bold")
    ax.set_xlabel("Maximum Softmax Probability")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(plot_dir / "03_confidence_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Batch Loss Curve
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(np.arange(1, len(batch_losses) + 1), batch_losses, linewidth=1.2, label="Batch Loss")
    ax.set_title("Evaluation Loss Across Test Batches", fontsize=16, fontweight="bold")
    ax.set_xlabel("Batch")
    ax.set_ylabel("Cross Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_dir / "04_batch_loss.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Summary Figure
    fig, ax = plt.subplots(figsize=(9, 5))
    metric_names = ["Top-1 Accuracy", "Top-5 Accuracy"]
    metric_values = [accuracy, top5_accuracy]
    bars = ax.bar(metric_names, metric_values)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("LoRaFB-SNet Performance Summary", fontsize=16, fontweight="bold")
    for bar, value in zip(bars, metric_values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 2, f"{value:.2f}%", ha="center", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(plot_dir / "05_performance_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    save_kwargs = dict(
        predictions=predictions,
        labels=labels,
        confidences=confidences,
        correctness=correctness,
        confusion_matrix=cm,
        class_accuracy=class_accuracy,
        batch_losses=np.asarray(batch_losses),
        top1_accuracy=accuracy,
        top5_accuracy=top5_accuracy,
        test_loss=test_loss,
    )
    if logits is not None:
        save_kwargs["logits"] = logits
    if train_counts is not None:
        save_kwargs["train_counts"] = np.asarray(train_counts)

    np.savez(plot_dir / "evaluation_metrics.npz", **save_kwargs)
    print(f"All plots saved to: {plot_dir.resolve()}", flush=True)

    if logits is not None and train_counts is not None:
        evaluate_logit_adjustment(logits, labels, np.asarray(train_counts))

    if return_details:
        return {"top1_accuracy": accuracy, "top5_accuracy": top5_accuracy, "test_loss": test_loss}
    return accuracy, test_loss

ZERO_IDS = [16, 19, 34, 35, 37, 45, 47, 55, 57, 59, 60, 98]
STILL_ZERO_IDS = [19, 34, 35, 47, 55]

@torch.inference_mode()
def audit_fold(model, test_loader, device, num_classes=101, fold_name="fold1"):
    model.eval()
    all_preds, all_labels = [], []

    for batch in test_loader:
        if batch is None:
            continue
        clips, labels = (batch["video"], batch["label"]) if isinstance(batch, dict) else (batch[0], batch[1])
        clips = clips.to(device, non_blocking=True).permute(1, 0, 2, 3, 4).contiguous()

        functional.reset_net(model)
        out = model(clips)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.ndim == 3:
            out = out.mean(0)

        preds = out.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)

    top1 = 100.0 * (preds == labels).mean()
    col_sums = np.bincount(preds, minlength=num_classes)
    top_hubs = np.argsort(col_sums)[::-1][:5]

    zero_classes_this_fold = []
    for c in range(num_classes):
        m = (labels == c)
        if m.any() and (preds[m] == c).mean() == 0.0:
            zero_classes_this_fold.append(c)

    overlap_still_zero = sorted(set(zero_classes_this_fold) & set(STILL_ZERO_IDS))
    still_zero_acc = {
        c: round(100.0 * (preds[labels == c] == c).mean(), 2)
        for c in STILL_ZERO_IDS if (labels == c).any()
    }

    print(f"\n========== {fold_name} AUDIT ==========")
    print(f"Top-1 Acc: {top1:.2f}% | Total 0%-classes: {len(zero_classes_this_fold)}")
    print(f"0%-classes list: {zero_classes_this_fold}")
    print(f"Overlap with Fold1 still-zero {STILL_ZERO_IDS}: {overlap_still_zero}")
    print(f"Fold1 still-zero acc here: {still_zero_acc}")
    print(f"Top-5 Hubs (class:col_sum): {[(int(h), int(col_sums[h])) for h in top_hubs]}")
    print("========================================\n", flush=True)

    return {
        "fold": fold_name,
        "top1": top1,
        "zero_classes": zero_classes_this_fold,
        "max_col_sum": int(col_sums.max()),
        "still_zero_acc": still_zero_acc,
    }

class VideoAntiShortcutAug(nn.Module):
    """اعمال یکسانِ augmentation روی تمام فریم‌های یک کلیپ (B, T, C, H, W) در بازهٔ [-1, 1]."""
    def __init__(self, p_flip=0.5, p_jitter=0.6, p_erase=0.25):
        super().__init__()
        self.p_flip = p_flip
        self.p_jitter = p_jitter
        self.p_erase = p_erase
        self.jitter = T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02)
        self.erase = T.RandomErasing(p=1.0, scale=(0.02, 0.15), ratio=(0.3, 3.3), value=0.0)

    def forward(self, clips: torch.Tensor) -> torch.Tensor:
        # clips: (B, T, C, H, W) in [-1, 1]
        out = clips.clone()
        B = out.size(0)
        for i in range(B):
            vid = out[i]  # (T, C, H, W)
            if torch.rand(1).item() < self.p_flip:
                vid = torch.flip(vid, dims=[-1])
            if torch.rand(1).item() < self.p_jitter:
                # موقتاً به [0, 1] برای ColorJitter و بازگشت به [-1, 1]
                vid_01 = ((vid + 1.0) * 0.5).clamp(0.0, 1.0)
                vid_01 = self.jitter(vid_01)
                vid = vid_01 * 2.0 - 1.0
            if torch.rand(1).item() < self.p_erase:
                vid = self.erase(vid)
            out[i] = vid
        return out


def build_optimizer_with_split_lr(model, lr_backbone=2e-5, lr_head=3e-4, weight_decay=2e-4):
    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(k in name.lower() for k in ["fc", "classifier", "head"]):
            head_params.append(p)
        else:
            backbone_params.append(p)

    print(f"[Opt] backbone params: {len(backbone_params)} (lr={lr_backbone}) | head params: {len(head_params)} (lr={lr_head})")
    return torch.optim.AdamW(
        [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ],
        weight_decay=weight_decay,
    )


@torch.inference_mode()
def quick_eval(model, loader, criterion, device, num_classes=101):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []

    for batch in loader:
        if batch is None:
            continue
        clips, labels = (batch["video"], batch["label"]) if isinstance(batch, dict) else (batch[0], batch[1])
        clips = clips.to(device, non_blocking=True).permute(1, 0, 2, 3, 4).contiguous()
        labels = labels.to(device, non_blocking=True)

        functional.reset_net(model)
        out = model(clips)
        if isinstance(out, (tuple, list)):
            out = out[0]
        if out.ndim == 3:
            out = out.mean(0)

        loss = criterion(out, labels)
        bs = labels.size(0)
        total_loss += loss.item() * bs
        total += bs

        preds = out.argmax(dim=1)
        correct += (preds == labels).sum().item()
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    preds = np.concatenate(all_preds, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    col_sums = np.bincount(preds, minlength=num_classes)

    zero_left = sum((preds[labels == c] == c).mean() == 0.0 for c in ZERO_IDS if (labels == c).any())
    still_zero_acc = {
        c: round(100.0 * (preds[labels == c] == c).mean(), 1)
        for c in STILL_ZERO_IDS if (labels == c).any()
    }

    return {
        "loss": total_loss / max(1, total),
        "top1": 100.0 * correct / max(1, total),
        "zero_left": zero_left,
        "max_col_sum": int(col_sums.max()),
        "still_zero_acc": still_zero_acc,
    }


def run_ablation_finetune(
    model,
    train_loader,
    test_loader,
    device,
    num_classes=101,
    epochs=5,
    label_smoothing=0.05,
    lr_backbone=2e-5,
    lr_head=3e-4,
    weight_decay=2e-4,
    save_path="lorafb_snet18_ablation.pth",
):
    aug = VideoAntiShortcutAug(p_flip=0.5, p_jitter=0.6, p_erase=0.25).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = build_optimizer_with_split_lr(model, lr_backbone, lr_head, weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_top1 = -1.0
    print("\n[Ablation] Starting controlled fine-tuning...", flush=True)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss, tr_correct, tr_total = 0.0, 0, 0

        for batch in train_loader:
            if batch is None:
                continue
            clips, labels = (batch["video"], batch["label"]) if isinstance(batch, dict) else (batch[0], batch[1])
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Anti-shortcut augmentation in (B, T, C, H, W)
            clips = aug(clips)
            # -> (T, B, C, H, W)
            clips = clips.permute(1, 0, 2, 3, 4).contiguous()

            optimizer.zero_grad(set_to_none=True)
            functional.reset_net(model)
            out = model(clips)
            if isinstance(out, (tuple, list)):
                out = out[0]
            if out.ndim == 3:
                out = out.mean(0)

            loss = criterion(out, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            bs = labels.size(0)
            tr_loss += loss.item() * bs
            tr_correct += (out.argmax(dim=1) == labels).sum().item()
            tr_total += bs

        scheduler.step()
        tr_acc = 100.0 * tr_correct / max(1, tr_total)
        tr_loss_avg = tr_loss / max(1, tr_total)

        ev = quick_eval(model, test_loader, criterion, device, num_classes=num_classes)
        dt = time.time() - t0

        print(
            f"Epoch [{epoch}/{epochs}] ({dt:.1f}s) | "
            f"Train: loss={tr_loss_avg:.4f}, acc={tr_acc:.2f}% | "
            f"Test: loss={ev['loss']:.4f}, acc={ev['top1']:.2f}% | "
            f"zero_left={ev['zero_left']}/12 | max_hub={ev['max_col_sum']} | "
            f"still_zero_acc={ev['still_zero_acc']}",
            flush=True,
        )

        if ev["top1"] > best_top1:
            best_top1 = ev["top1"]
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved new best checkpoint ({best_top1:.2f}%) to {save_path}", flush=True)

    return best_top1