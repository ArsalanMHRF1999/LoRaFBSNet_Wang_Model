
import torch
import numpy as np
import matplotlib.pyplot as plt
from spikingjelly.activation_based import functional
from pathlib import Path
from torch.utils.data import Dataset
from torchvision import transforms
from decord import VideoReader, cpu

class UCF101MultiClipDecordDataset(Dataset):
    """
    Dataset class that extracts N uniformly spaced clips per video for testing.
    """
    def __init__(
        self,
        split_file: str | Path,
        class_ind_file: str | Path,
        video_root: str | Path,
        num_clips: int = 5,
        frames_per_clip: int = 16,
        step_between_clips: int = 16,
    ):
        self.num_clips = num_clips
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        
        # 1. Load class mapping from classInd.txt (0-based)
        self.class_to_idx = {}
        with open(class_ind_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    self.class_to_idx[parts[1]] = int(parts[0]) - 1

        # 2. Parse split file (e.g. testlist01.txt)
        self.samples = []
        video_root = Path(video_root)
        with open(split_file, "r", encoding="utf-8") as f:
            for line in f:
                rel_path = line.strip().split()[0]
                class_name = rel_path.split("/")[0]
                label = self.class_to_idx[class_name]
                
                # Locate full path on disk
                full_path = video_root / rel_path
                if not full_path.exists():
                    # Fallback search across subdirectories
                    found = list(video_root.rglob(Path(rel_path).name))
                    if found:
                        full_path = found[0]
                    else:
                        continue
                self.samples.append((full_path, label))

        # 3. Spatial Transforms (Validation/Test Center Crop)
        self.resize_prim = transforms.Resize((256, 340), antialias=True)
        self.crop_size = (256, 256)
        self.resize_final = transforms.Resize((224, 224), antialias=True)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def __len__(self):
        return len(self.samples)

    def _process_clip_frames(self, frames):
        # frames shape: (T, H, W, C) -> permute to (T, C, H, W)
        clip = frames.permute(0, 3, 1, 2).to(torch.float32) / 255.0
        clip = self.resize_prim(clip)
        
        _, _, h, w = clip.shape
        th, tw = self.crop_size
        i = max(0, (h - th) // 2)
        j = max(0, (w - tw) // 2)
        
        clip = transforms.functional.crop(clip, i, j, th, tw)
        clip = self.resize_final(clip)
        clip = self.normalize(clip)
        return clip  # Shape: (T, C, H, W)

    def __getitem__(self, idx: int):
        avi_path, label = self.samples[idx]
        vr = VideoReader(str(avi_path), ctx=cpu(0))
        num_frames = len(vr)

        span = (self.frames_per_clip - 1) * self.step_between_clips + 1
        
        if num_frames >= span:
            max_start = num_frames - span
            # Generate N uniformly spaced start frame indices across the video
            start_indices = np.linspace(0, max_start, self.num_clips, dtype=int)
        else:
            # Short video: repeat identical indices for all N clips
            start_indices = [0] * self.num_clips

        multi_clips = []
        for start in start_indices:
            if num_frames >= span:
                indices = [start + i * self.step_between_clips for i in range(self.frames_per_clip)]
            else:
                indices = torch.linspace(0, max(0, num_frames - 1), steps=self.frames_per_clip).long().tolist()
            
            frames = torch.from_numpy(vr.get_batch(indices).asnumpy())
            clip_tensor = self._process_clip_frames(frames)
            multi_clips.append(clip_tensor)

        # Stack N clips -> Shape: (num_clips, T, C, H, W)
        multi_clips_tensor = torch.stack(multi_clips, dim=0)
        return multi_clips_tensor, label

def evaluate_model(
    model,
    test_loader,
    criterion,
    device,
    num_classes,
    class_names=None,
    plot_dir="evaluation_results",
    return_details=False
):
    model.eval()

    print("Model loaded successfully!", flush=True)

    # ==========================================
    # 1. Evaluation variables
    # ==========================================

    total_loss = 0.0
    correct = 0
    total = 0
    top5_correct = 0

    all_predictions = []
    all_labels = []
    all_confidences = []
    all_correctness = []

    batch_losses = []

    # ==========================================
    # 2. Evaluation loop
    # ==========================================

    print("\nStarting evaluation...\n", flush=True)

    with torch.inference_mode():
        for batch_idx, (clips, labels) in enumerate(test_loader):
            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # B,T,C,H,W -> T,B,C,H,W
            clips = clips.permute(1, 0, 2, 3, 4).contiguous()

            functional.reset_net(model)

            # Forward
            outputs = model(clips)

            # Temporal average
            outputs = outputs.mean(0)

            loss = criterion(outputs, labels)

            # Predictions
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = probabilities.max(dim=1)
            batch_size = labels.size(0)

            # Top-1
            batch_correct = predicted.eq(labels)
            correct += batch_correct.sum().item()
            total += batch_size

            # Top-5
            top5_predictions = probabilities.topk(
                min(5, num_classes), dim=1
            ).indices
            top5_correct += top5_predictions.eq(
                labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            # Loss
            total_loss += loss.item() * batch_size
            batch_losses.append(loss.item())

            # Store results
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            all_confidences.extend(confidence.cpu().numpy())
            all_correctness.extend(batch_correct.cpu().numpy())

            if batch_idx % 10 == 0:
                current_acc = 100.0 * correct / total
                print(
                    f"Batch [{batch_idx+1}/{len(test_loader)}] | "
                    f"Loss: {loss.item():.4f} | "
                    f"Running Acc: {current_acc:.2f}%",
                    flush=True
                )

    # ==========================================
    # 3. Calculate final metrics
    # ==========================================

    if total == 0:
        raise ValueError("The test_loader returned no samples.")

    test_loss = total_loss / total
    accuracy = 100.0 * correct / total
    top5_accuracy = 100.0 * top5_correct / total
    predictions = np.asarray(all_predictions)
    labels = np.asarray(all_labels)
    confidences = np.asarray(all_confidences)
    correctness = np.asarray(all_correctness, dtype=bool)

    print("\n========== FINAL RESULTS ==========")
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Top-1 Acc:     {accuracy:.2f}%")
    print(f"Top-5 Acc:     {top5_accuracy:.2f}%")

    print("===================================\n", flush=True)

    # ==========================================
    # 6. Prepare plot directory
    # ==========================================

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]

    if len(class_names) != num_classes:
        raise ValueError("class_names must contain num_classes entries.")

    # ==========================================
    # 4. Confusion Matrix
    # ==========================================

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, predictions), 1)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0
    )

    fig, ax = plt.subplots(figsize=(16, 14))

    im = ax.imshow(
        cm_normalized,
        interpolation="nearest",
        cmap="Blues",
        vmin=0,
        vmax=1
    )

    ax.set_title(
        "LoRaFB-SNet - Normalized Confusion Matrix",
        fontsize=17,
        fontweight="bold",
        pad=18
    )

    ax.set_xlabel("Predicted Class", fontsize=12)
    ax.set_ylabel("True Class", fontsize=12)
    ax.set_xticks(np.arange(num_classes))
    ax.set_yticks(np.arange(num_classes))
    ax.set_xticklabels(class_names, rotation=90, fontsize=5)
    ax.set_yticklabels(class_names, fontsize=5)

    fig.colorbar(im, ax=ax, label="Normalized Frequency")
    plt.tight_layout()
    plt.savefig(
        plot_dir / "01_confusion_matrix.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # 5. Per-Class Accuracy
    # ==========================================

    class_accuracy = np.divide(
        np.diag(cm),
        row_sums.flatten(),
        out=np.full(num_classes, np.nan),
        where=row_sums.flatten() != 0
    ) * 100

    valid_classes = np.where(~np.isnan(class_accuracy))[0]

    sorted_classes = valid_classes[
        np.argsort(class_accuracy[valid_classes])
    ]

    # Select 20 weakest and 20 strongest classes
    selected = np.concatenate([
        sorted_classes[:20],
        sorted_classes[-20:]
    ])

    fig, ax = plt.subplots(figsize=(13, 12))

    values = class_accuracy[selected]
    names = [class_names[i] for i in selected]

    bars = ax.barh(names, values)

    ax.set_title(
        "Per-Class Recognition Accuracy",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Accuracy (%)")
    ax.set_xlim(0, 105)

    ax.grid(axis="x", alpha=0.25)

    for bar, value in zip(bars, values):
        ax.text(
            value + 1,
            bar.get_y() + bar.get_height()/2,
            f"{value:.1f}%",
            va="center",
            fontsize=8
        )

    plt.tight_layout()
    plt.savefig(
        plot_dir / "02_per_class_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # ==========================================
    # 9. Confidence Distribution
    # ==========================================

    correct_conf = confidences[correctness]
    incorrect_conf = confidences[~correctness]

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.hist(
        correct_conf,
        bins=30,
        alpha=0.65,
        density=True,
        label="Correct Predictions"
    )

    ax.hist(
        incorrect_conf,
        bins=30,
        alpha=0.65,
        density=True,
        label="Incorrect Predictions"
    )

    ax.set_title(
        "Prediction Confidence Distribution",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Maximum Softmax Probability")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.2)

    plt.tight_layout()

    plt.savefig(
        plot_dir / "03_confidence_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # 10. Batch Loss Curve
    # ==========================================

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        np.arange(1, len(batch_losses) + 1),
        batch_losses,
        linewidth=1.2,
        label="Batch Loss"
    )

    ax.set_title(
        "Evaluation Loss Across Test Batches",
        fontsize=16,
        fontweight="bold"
    )

    ax.set_xlabel("Batch")
    ax.set_ylabel("Cross Entropy Loss")
    ax.legend()
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(
        plot_dir / "04_batch_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # ==========================================
    # 11. Summary Figure
    # ==========================================

    fig, ax = plt.subplots(figsize=(9, 5))
    metric_names = ["Top-1 Accuracy", "Top-5 Accuracy"]
    metric_values = [accuracy, top5_accuracy]
    bars = ax.bar(metric_names, metric_values)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(
        "LoRaFB-SNet Performance Summary",
        fontsize=16,
        fontweight="bold"
    )

    for bar, value in zip(bars, metric_values):
        ax.text(
            bar.get_x() + bar.get_width()/2,
            value + 2,
            f"{value:.2f}%",
            ha="center",
            fontweight="bold"
        )

    ax.grid(axis="y", alpha=0.2)
    plt.tight_layout()
    plt.savefig(
        plot_dir / "05_performance_summary.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    # ==========================================
    # 12. Save numerical results
    # ==========================================

    np.savez(
        plot_dir / "evaluation_metrics.npz",
        predictions=predictions,
        labels=labels,
        confidences=confidences,
        correctness=correctness,
        confusion_matrix=cm,
        class_accuracy=class_accuracy,
        batch_losses=np.asarray(batch_losses),
        top1_accuracy=accuracy,
        top5_accuracy=top5_accuracy,
        test_loss=test_loss
    )

    print(f"All plots saved to: {plot_dir.resolve()}", flush=True)

    if return_details:
        return {
            "top1_accuracy": accuracy,
            "top5_accuracy": top5_accuracy,
            "test_loss": test_loss
        }
    return accuracy, test_loss


def evaluate_model_multiclip(
    model,
    test_loader,
    criterion,
    device,
    num_classes=101,
    plot_dir="evaluation_results",
):
    model.eval()
    print("\nStarting Multi-Clip Evaluation...\n", flush=True)

    total_loss = 0.0
    correct = 0
    top5_correct = 0
    total = 0

    all_predictions = []
    all_labels = []
    batch_losses = []

    with torch.inference_mode():
        for batch_idx, (multi_clips, labels) in enumerate(test_loader):
            # multi_clips shape: (B, num_clips, T, C, H, W)
            labels = labels.to(device, non_blocking=True)
            batch_size, num_clips, T, C, H, W = multi_clips.shape

            video_clip_probs = []

            for c in range(num_clips):
                # Extract single clip across the batch: (B, T, C, H, W)
                clip = multi_clips[:, c, :, :, :, :].to(device, non_blocking=True)
                
                # Permute for SNN input format: (B, T, C, H, W) -> (T, B, C, H, W)
                clip = clip.permute(1, 0, 2, 3, 4).contiguous()

                # 1. CRITICAL: Reset SNN neuron state before running each clip
                functional.reset_net(model)

                # Forward pass through LoRaFB-SNet
                outputs = model(clip)          # Shape: (T, B, num_classes)
                outputs = outputs.mean(0)      # Temporal average -> (B, num_classes)

                # Calculate class probability distribution for this clip
                probs = torch.softmax(outputs, dim=1)  # (B, num_classes)
                video_clip_probs.append(probs)

            # 2. Average probability logits across all N clips per video
            avg_probs = torch.stack(video_clip_probs, dim=0).mean(dim=0) # (B, num_classes)

            # Compute Cross-Entropy Loss on averaged predictions
            loss = criterion(torch.log(avg_probs + 1e-8), labels)

            # Predictions
            confidence, predicted = avg_probs.max(dim=1)
            batch_correct = predicted.eq(labels)

            correct += batch_correct.sum().item()
            total += batch_size

            # Top-5 Accuracy
            top5_preds = avg_probs.topk(min(5, num_classes), dim=1).indices
            top5_correct += top5_preds.eq(labels.unsqueeze(1)).any(dim=1).sum().item()

            total_loss += loss.item() * batch_size
            batch_losses.append(loss.item())

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(test_loader):
                current_acc = 100.0 * correct / total
                print(
                    f"Batch [{batch_idx+1}/{len(test_loader)}] | "
                    f"Avg Clip Loss: {loss.item():.4f} | "
                    f"Running Top-1 Acc: {current_acc:.2f}%",
                    flush=True
                )

    test_loss = total_loss / total
    top1_acc = 100.0 * correct / total
    top5_acc = 100.0 * top5_correct / total

    print("\n========== MULTI-CLIP TEST RESULTS ==========")
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Top-1 Acc:     {top1_acc:.2f}%")
    print(f"Top-5 Acc:     {top5_acc:.2f}%")
    print("=============================================\n", flush=True)

    return top1_acc, top5_acc, test_loss
