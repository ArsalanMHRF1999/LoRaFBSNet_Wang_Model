import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import nn
import matplotlib.pyplot as plt
from spikingjelly.activation_based import functional
import csv

try:
    from decord import VideoReader, cpu
    HAS_DECORD = True
except Exception:
    HAS_DECORD = False
    import cv2

def read_mid_frame(avi_path: Path) -> Image.Image:
    if HAS_DECORD:
        vr = VideoReader(str(avi_path), ctx=cpu(0))
        idx = len(vr) // 2
        frame = vr[idx].asnumpy()
    else:
        cap = cv2.VideoCapture(str(avi_path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return Image.new("RGB", (320, 240), (40, 40, 40))
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(frame)

def make_group_contact_sheet(
    ucf_root: Path,
    class_name: str,
    train_list_file: Path,
    test_list_file: Path,
    out_path: Path,
    tile_size=(240, 180),
):
    def parse_split(p: Path):
        groups = defaultdict(list)
        for line in p.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rel = line.split()[0]
            parts = Path(rel).parts
            if parts[0] != class_name:
                continue
            m = re.search(r"_g(\d+)_c(\d+)\.avi$", parts[-1])
            if m:
                groups[f"g{m.group(1)}"].append(ucf_root / rel)
        return groups

    train_g = parse_split(train_list_file)
    test_g = parse_split(test_list_file)

    cols = 5
    rows = 5
    canvas = Image.new("RGB", (cols * tile_size[0], rows * tile_size[1]), (20, 20, 20))
    draw = ImageDraw.Draw(canvas)

    for g_idx in range(1, 26):
        g_key = f"g{g_idx:02d}"
        if g_key in test_g:
            split_tag, color = "TEST", (220, 60, 60)
            sample_path = sorted(test_g[g_key])[0]
        elif g_key in train_g:
            split_tag, color = "TRAIN", (60, 180, 90)
            sample_path = sorted(train_g[g_key])[0]
        else:
            split_tag, color = "NONE", (120, 120, 120)
            sample_path = None

        img = read_mid_frame(sample_path).resize(tile_size) if sample_path and sample_path.exists() else Image.new("RGB", tile_size, (35, 35, 35))
        r, c = divmod(g_idx - 1, cols)
        x0, y0 = c * tile_size[0], r * tile_size[1]
        canvas.paste(img, (x0, y0))
        draw.rectangle([x0 + 4, y0 + 4, x0 + 135, y0 + 28], fill=color)
        draw.text((x0 + 10, y0 + 10), f"{g_key} | {split_tag}", fill=(255, 255, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"Saved: {out_path} | train groups: {sorted(train_g)} | test groups: {sorted(test_g)}")


def parse_class_ind(class_ind_file: Path) -> dict[int, str]:
    mapping = {}
    for line in Path(class_ind_file).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        idx_str, name = line.split()[:2]
        mapping[int(idx_str) - 1] = name  # 0-based
    return mapping


def audit_labels(
    train_dataset,
    test_dataset,
    class_ind_file: Path | None = None,
    val_dataset=None,
):
    print("=== 1. Label Maps ===")
    train_map = getattr(train_dataset, "class_to_idx", None)
    test_map = getattr(test_dataset, "class_to_idx", None)
    print("train class_to_idx == test class_to_idx:", train_map == test_map)

    if class_ind_file and Path(class_ind_file).exists():
        official_idx_to_name = parse_class_ind(Path(class_ind_file))
        official_name_to_idx = {v: k for k, v in official_idx_to_name.items()}
        if train_map is not None:
            mismatches = [
                (k, v, official_name_to_idx.get(k))
                for k, v in train_map.items()
                if official_name_to_idx.get(k) != v
            ]
            print(f"Mismatch vs classInd.txt: {len(mismatches)}")
            if mismatches:
                print("First 10 mismatches:", mismatches[:10])

    print("\n=== 2. Split Sample Label Ranges ===")
    for name, ds in [("train", train_dataset), ("val", val_dataset), ("test", test_dataset)]:
        if ds is None:
            continue
        samples = getattr(ds, "samples", None)
        if not samples:
            print(f"{name}: no .samples attribute")
            continue
        labels = []
        for s in samples:
            if isinstance(s, dict):
                lbl = s.get("label", s.get("target"))
            elif isinstance(s, (tuple, list)):
                # اغلب (path, label) یا (video_id, label, ...)
                lbl = next((x for x in s[1:] if isinstance(x, int)), s[-1])
            else:
                lbl = getattr(s, "label", getattr(s, "target", None))
            if isinstance(lbl, int):
                labels.append(lbl)
        if labels:
            print(
                f"{name}: n={len(samples)}, min={min(labels)}, max={max(labels)}, "
                f"unique={len(set(labels))}"
            )



def audit_eval_parity(model, train_loader, test_loader, device):
    model.eval()

    bn_training = [
        name for name, m in model.named_modules()
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm) and m.training
    ]
    print(f"BatchNorm still in train mode: {len(bn_training)}")

    for split_name, loader in [("train", train_loader), ("test", test_loader)]:
        batch = next(iter(loader))
        x = batch[0] if isinstance(batch, (tuple, list)) else batch["video"]
        y = batch[1] if isinstance(batch, (tuple, list)) else batch["label"]
        x_f = x.float()
        print(
            f"{split_name}: shape={tuple(x.shape)}, dtype={x.dtype}, "
            f"min={x_f.min().item():.3f}, max={x_f.max().item():.3f}, "
            f"mean={x_f.mean().item():.3f}, std={x_f.std().item():.3f}, "
            f"y_range=({y.min().item()}, {y.max().item()})"
        )

    x_test = next(iter(test_loader))[0].to(device)
    with torch.no_grad():
        if hasattr(model, "reset"):
            model.reset()
        out1 = model(x_test)
        if isinstance(out1, (tuple, list)):
            out1 = out1[0]

        if hasattr(model, "reset"):
            model.reset()
        out2 = model(x_test)
        if isinstance(out2, (tuple, list)):
            out2 = out2[0]

        out3 = model(x_test)
        if isinstance(out3, (tuple, list)):
            out3 = out3[0]

    print("max |out1 - out2| (with reset):", (out1 - out2).abs().max().item())
    print("max |out1 - out3| (without reset):", (out1 - out3).abs().max().item())


_GROUP_RE = re.compile(r"_g(\d+)_c(\d+)", re.IGNORECASE)


def _parse_group_and_video(meta_item, fallback_idx: int, label: int, class_names):
    if meta_item is None:
        return None, None
    s = str(meta_item)
    m = _GROUP_RE.search(s)
    if not m:
        return "unknown", f"{class_names[label]}_{fallback_idx}"
    grp = f"g{int(m.group(1)):02d}"
    clip_id = m.group(2)
    cls_prefix = s.split("/")[0] if "/" in s else class_names[label]
    vid_key = f"{cls_prefix}/{grp}_c{clip_id}"
    return grp, vid_key


def evalـby_group(
    model,
    test_loader,
    device,
    num_classes,
    criterion=nn.CrossEntropyLoss(),
    class_names=None,
    plot_dir="evaluation_results",
    return_details=False,
    target_class="Basketball",
):
    model.eval()
    print("Model loaded successfully!", flush=True)

    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names must contain num_classes entries.")

    total_loss = 0.0
    correct = 0
    total = 0
    top5_correct = 0

    all_predictions = []
    all_labels = []
    all_confidences = []
    all_correctness = []
    all_groups = []
    batch_losses = []

    group_clip_stats = defaultdict(lambda: [0, 0])          # grp -> [correct, total]
    class_group_clip_stats = defaultdict(lambda: [0, 0])    # (cls_name, grp) -> [correct, total]
    video_logits = defaultdict(list)                        # (cls_name, grp, vid_key) -> list[logits_np]
    video_labels = {}

    print("\nStarting evaluation...\n", flush=True)

    with torch.inference_mode():
        for batch_idx, batch in enumerate(test_loader):
            if batch is None:
                print(
                    f"Batch [{batch_idx+1}/{len(test_loader)}] is empty. Skipping.",
                    flush=True,
                )
                continue

            if isinstance(batch, dict):
                clips = batch["video"]
                labels = batch["label"]
                metas = batch.get("path") or batch.get("video_path") or batch.get("video_id")
            else:
                clips, labels = batch[0], batch[1]
                metas = batch[2] if len(batch) > 2 else None

            clips = clips.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # B,T,C,H,W -> T,B,C,H,W
            clips = clips.permute(1, 0, 2, 3, 4).contiguous()

            functional.reset_net(model)
            outputs = model(clips)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]

            # Temporal average if time dimension is present
            if outputs.ndim == 3:
                outputs = outputs.mean(0)

            loss = criterion(outputs, labels)

            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = probabilities.max(dim=1)
            batch_size = labels.size(0)

            batch_correct = predicted.eq(labels)
            correct += batch_correct.sum().item()
            total += batch_size

            top5_predictions = probabilities.topk(
                min(5, num_classes), dim=1
            ).indices
            top5_correct += top5_predictions.eq(
                labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            total_loss += loss.item() * batch_size
            batch_losses.append(loss.item())

            pred_np = predicted.cpu().numpy()
            lbl_np = labels.cpu().numpy()
            conf_np = confidence.cpu().numpy()
            corr_np = batch_correct.cpu().numpy()
            logits_np = outputs.detach().cpu().numpy()

            all_predictions.extend(pred_np)
            all_labels.extend(lbl_np)
            all_confidences.extend(conf_np)
            all_correctness.extend(corr_np)

            for i in range(batch_size):
                lbl = int(lbl_np[i])
                ok = int(corr_np[i])
                cls_name = class_names[lbl]
                meta_i = metas[i] if metas is not None else None
                grp, vid_key = _parse_group_and_video(meta_i, total - batch_size + i, lbl, class_names)

                all_groups.append(grp if grp is not None else "")
                if grp is not None:
                    group_clip_stats[grp][1] += 1
                    group_clip_stats[grp][0] += ok
                    class_group_clip_stats[(cls_name, grp)][1] += 1
                    class_group_clip_stats[(cls_name, grp)][0] += ok
                    video_logits[(cls_name, grp, vid_key)].append(logits_np[i])
                    video_labels[(cls_name, grp, vid_key)] = lbl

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

    print("\n========== FINAL RESULTS ==========")
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Top-1 Acc:     {accuracy:.2f}%")
    print(f"Top-5 Acc:     {top5_accuracy:.2f}%")

    video_acc = None
    if video_logits:
        vid_correct = 0
        target_grp_stats = defaultdict(lambda: [0, 0])
        for (cls_name, grp, vid_key), l_list in video_logits.items():
            mean_logit = np.mean(np.stack(l_list, axis=0), axis=0)
            pred_v = int(np.argmax(mean_logit))
            ok_v = int(pred_v == video_labels[(cls_name, grp, vid_key)])
            vid_correct += ok_v
            if cls_name == target_class:
                target_grp_stats[grp][0] += ok_v
                target_grp_stats[grp][1] += 1
        video_acc = 100.0 * vid_correct / len(video_logits)
        print(f"Video-Level:   {video_acc:.2f}% ({vid_correct}/{len(video_logits)})")

    print("===================================\n", flush=True)

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # 1. Confusion Matrix
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (labels, predictions), 1)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_normalized = np.divide(
        cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0
    )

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

    # 2. Per-Class Accuracy
    class_accuracy = np.divide(
        np.diag(cm),
        row_sums.flatten(),
        out=np.full(num_classes, np.nan),
        where=row_sums.flatten() != 0,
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

    # 3. Confidence Distribution
    correct_conf = confidences[correctness]
    incorrect_conf = confidences[~correctness]
    fig, ax = plt.subplots(figsize=(10, 6))
    if len(correct_conf):
        ax.hist(correct_conf, bins=30, alpha=0.65, density=True, label="Correct Predictions")
    if len(incorrect_conf):
        ax.hist(incorrect_conf, bins=30, alpha=0.65, density=True, label="Incorrect Predictions")
    ax.set_title("Prediction Confidence Distribution", fontsize=16, fontweight="bold")
    ax.set_xlabel("Maximum Softmax Probability")
    ax.set_ylabel("Density")
    ax.legend()
    ax.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(plot_dir / "03_confidence_distribution.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Batch Loss Curve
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

    # 5. Summary Figure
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

    # 6. Group-level audit (when path/video_id metadata is available)
    if group_clip_stats:
        groups_sorted = sorted(group_clip_stats.keys())
        grp_accs = [
            100.0 * group_clip_stats[g][0] / max(1, group_clip_stats[g][1])
            for g in groups_sorted
        ]
        with open(plot_dir / "group_accuracy.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["group", "correct_clips", "total_clips", "clip_acc_pct"])
            for g, acc in zip(groups_sorted, grp_accs):
                c, n = group_clip_stats[g]
                writer.writerow([g, c, n, f"{acc:.2f}"])

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.bar(groups_sorted, grp_accs)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Clip Accuracy (%)")
        ax.set_title("Test Accuracy by Group (Group-Shift Audit)", fontsize=15, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(plot_dir / "06_group_accuracy.png", dpi=300, bbox_inches="tight")
        plt.close()

        print(f"=== {target_class} Video-Level Acc by Group ===")
        for g in sorted(target_grp_stats):
            c, n = target_grp_stats[g]
            print(f"  {g}: {c}/{n} ({100.0 * c / max(1, n):.1f}%)")

    np.savez(
        plot_dir / "evaluation_metrics.npz",
        predictions=predictions,
        labels=labels,
        confidences=confidences,
        correctness=correctness,
        groups=np.asarray(all_groups),
        confusion_matrix=cm,
        class_accuracy=class_accuracy,
        batch_losses=np.asarray(batch_losses),
        top1_accuracy=accuracy,
        top5_accuracy=top5_accuracy,
        video_accuracy=np.nan if video_acc is None else video_acc,
        test_loss=test_loss,
    )

    print(f"All plots saved to: {plot_dir.resolve()}", flush=True)

    if return_details:
        return {
            "top1_accuracy": accuracy,
            "top5_accuracy": top5_accuracy,
            "video_accuracy": video_acc,
            "test_loss": test_loss,
        }
    return accuracy, test_loss