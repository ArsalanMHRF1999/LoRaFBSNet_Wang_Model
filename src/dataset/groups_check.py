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
import time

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


def _extract_batch_meta(batch, loader, batch_start_idx: int, batch_size: int):
    if isinstance(batch, dict):
        metas = batch.get("path") or batch.get("video_path") or batch.get("video_id")
        if metas is not None:
            return metas
    elif isinstance(batch, (tuple, list)) and len(batch) > 2 and batch[2] is not None:
        return batch[2]

    ds = getattr(loader, "dataset", None)
    samples = getattr(ds, "samples", None)
    if samples is not None and batch_start_idx + batch_size <= len(samples):
        out = []
        for s in samples[batch_start_idx : batch_start_idx + batch_size]:
            if isinstance(s, dict):
                out.append(s.get("path") or s.get("video_path") or s.get("rel_path"))
            elif isinstance(s, (tuple, list)) and len(s) > 0:
                out.append(s[0])
            else:
                out.append(getattr(s, "path", None))
        if any(x is not None for x in out):
            return out
    return None


def _resolve_target_class(target_class, class_names):
    if target_class in class_names:
        idx = class_names.index(target_class)
        return idx, class_names[idx]

    if isinstance(target_class, int) or (
        isinstance(target_class, str) and target_class.isdigit()
    ):
        idx = int(target_class)
        if 0 <= idx < len(class_names):
            return idx, class_names[idx]

    norm = lambda s: str(s).strip().lower().replace("_", "").replace(" ", "")
    target_norm = norm(target_class)
    for i, name in enumerate(class_names):
        if norm(name) == target_norm:
            return i, name

    partial = [
        (i, name) for i, name in enumerate(class_names) if target_norm in norm(name)
    ]
    raise ValueError(
        f"target_class '{target_class}' not found in class_names. "
        f"Partial matches: {partial[:10]} | Sample class_names: {class_names[:5]}"
    )


def eval_by_group(
    model,
    test_loader,
    device,
    num_classes,
    class_names,
    plot_dir="evaluation_results_group",
    return_details=False,
    target_class="Basketball",
):
    model.eval()

    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names must contain num_classes entries.")

    target_idx, target_class = _resolve_target_class(target_class, class_names)

    clip_stats = defaultdict(lambda: [0, 0])       # grp -> [correct_clips, total_clips]
    video_logits = defaultdict(list)               # (grp, vid_key) -> list[logits_np]
    group_preds = defaultdict(list)                # grp -> list[pred_idx]
    group_confs = defaultdict(list)                # grp -> list[conf]

    seen_samples = 0
    matched_target_clips = 0

    with torch.inference_mode():
        for batch in test_loader:
            if batch is None:
                continue

            if isinstance(batch, dict):
                clips, labels = batch["video"], batch["label"]
            else:
                clips, labels = batch[0], batch[1]

            batch_size = labels.size(0)
            metas = _extract_batch_meta(batch, test_loader, seen_samples, batch_size)
            seen_samples += batch_size

            mask = labels == target_idx
            if not mask.any():
                continue

            target_indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
            clips_t = clips[target_indices].to(device, non_blocking=True)

            # B,T,C,H,W -> T,B,C,H,W
            clips_t = clips_t.permute(1, 0, 2, 3, 4).contiguous()

            functional.reset_net(model)
            outputs = model(clips_t)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            if outputs.ndim == 3:
                outputs = outputs.mean(0)

            probs = torch.softmax(outputs, dim=1)
            confs, preds = probs.max(dim=1)

            preds_np = preds.cpu().numpy()
            confs_np = confs.cpu().numpy()
            logits_np = outputs.detach().cpu().numpy()

            for k, orig_i in enumerate(target_indices.tolist()):
                meta_i = metas[orig_i] if metas is not None else None
                grp, vid_key = _parse_group_and_video(
                    meta_i, seen_samples - batch_size + orig_i, target_idx, class_names
                )
                if grp is None:
                    grp = "no_meta"
                    vid_key = f"{target_class}_idx_{seen_samples - batch_size + orig_i}"

                pred_c = int(preds_np[k])
                conf_c = float(confs_np[k])
                ok = int(pred_c == target_idx)

                clip_stats[grp][1] += 1
                clip_stats[grp][0] += ok
                matched_target_clips += 1

                group_preds[grp].append(pred_c)
                group_confs[grp].append(conf_c)
                video_logits[(grp, vid_key)].append(logits_np[k])

    if matched_target_clips == 0:
        raise ValueError(f"No samples found for target_class='{target_class}'.")

    vid_stats = defaultdict(lambda: [0, 0])  # grp -> [correct_videos, total_videos]
    for (grp, vid_key), l_list in video_logits.items():
        mean_logit = np.mean(np.stack(l_list, axis=0), axis=0)
        pred_v = int(np.argmax(mean_logit))
        vid_stats[grp][1] += 1
        vid_stats[grp][0] += int(pred_v == target_idx)

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    groups_sorted = sorted(clip_stats.keys())
    rows = []
    print(f"\n=== {target_class} (class {target_idx}) Group Breakdown ===")
    for g in groups_sorted:
        c_clip, n_clip = clip_stats[g]
        c_vid, n_vid = vid_stats[g]
        clip_acc = 100.0 * c_clip / max(1, n_clip)
        vid_acc = 100.0 * c_vid / max(1, n_vid)
        mean_conf = float(np.mean(group_confs[g])) if group_confs[g] else 0.0

        wrong_preds = [p for p in group_preds[g] if p != target_idx]
        top_wrong = max(set(wrong_preds), key=wrong_preds.count) if wrong_preds else -1
        top_wrong_name = class_names[top_wrong] if top_wrong >= 0 else "-"

        rows.append((g, c_clip, n_clip, clip_acc, c_vid, n_vid, vid_acc, mean_conf, top_wrong_name))
        print(
            f"  {g}: clip={c_clip}/{n_clip} ({clip_acc:5.1f}%) | "
            f"video={c_vid}/{n_vid} ({vid_acc:5.1f}%) | "
            f"conf={mean_conf:.2f} | top_err={top_wrong_name}"
        )

    csv_path = plot_dir / f"{target_class}_group_breakdown.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "group", "correct_clips", "total_clips", "clip_acc_pct",
            "correct_videos", "total_videos", "video_acc_pct",
            "mean_conf", "top_wrong_class",
        ])
        for r in rows:
            writer.writerow([
                r[0], r[1], r[2], f"{r[3]:.2f}",
                r[4], r[5], f"{r[6]:.2f}", f"{r[7]:.3f}", r[8],
            ])

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(groups_sorted))
    clip_accs = [r[3] for r in rows]
    vid_accs = [r[6] for r in rows]
    w = 0.38
    ax.bar(x - w / 2, clip_accs, width=w, label="Clip Acc (%)")
    ax.bar(x + w / 2, vid_accs, width=w, label="Video Acc (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(groups_sorted)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"{target_class} Accuracy by Group")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(plot_dir / f"{target_class}_group_accuracy.png", dpi=200)
    plt.close()

    overall_clip_acc = 100.0 * sum(v[0] for v in clip_stats.values()) / matched_target_clips
    total_vids = sum(v[1] for v in vid_stats.values())
    overall_vid_acc = 100.0 * sum(v[0] for v in vid_stats.values()) / max(1, total_vids)

    if return_details:
        return {
            "target_class": target_class,
            "clip_acc": overall_clip_acc,
            "video_acc": overall_vid_acc,
            "groups": {r[0]: {"clip_acc": r[3], "video_acc": r[6], "top_wrong": r[8]} for r in rows},
            "csv_path": str(csv_path),
        }
    return overall_clip_acc, overall_vid_acc

DEFAULT_COLLAPSE_CLASSES = [16, 19, 34, 35, 37, 45, 47, 55, 57, 59, 60, 98]


def eval_collapse_classes_by_group(
    model,
    test_loader,
    device,
    num_classes,
    class_names=None,
    collapse_classes=None,
    plot_dir="evaluation_results_collapse_groups",
    save_per_class_csv=True,
    return_details=False,
):
    model.eval()
    start_time = time.time()

    if class_names is None:
        class_names = [str(i) for i in range(num_classes)]
    if len(class_names) != num_classes:
        raise ValueError("class_names must contain num_classes entries.")

    if collapse_classes is None:
        collapse_classes = DEFAULT_COLLAPSE_CLASSES

    # Resolve class names or numeric indices consistently
    resolved = []
    for c in collapse_classes:
        idx, name = _resolve_target_class(c, class_names)
        resolved.append((idx, name))

    target_indices_set = {idx for idx, _ in resolved}
    idx_to_name = {idx: name for idx, name in resolved}

    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[CollapseAudit] Starting group evaluation for {len(resolved)} classes: "
        f"{[f'{i}:{n}' for i, n in resolved]}",
        flush=True,
    )

    # per_class[cls_idx] -> dict of stats
    clip_stats = {idx: defaultdict(lambda: [0, 0]) for idx, _ in resolved}
    video_logits = {idx: defaultdict(list) for idx, _ in resolved}
    group_preds = {idx: defaultdict(list) for idx, _ in resolved}
    group_confs = {idx: defaultdict(list) for idx, _ in resolved}

    seen_samples = 0
    matched_clips_total = 0
    num_batches = len(test_loader) if hasattr(test_loader, "__len__") else None
    log_every = max(1, (num_batches // 10)) if num_batches else 25

    with torch.inference_mode():
        for batch_idx, batch in enumerate(test_loader):
            if batch is None:
                print(f"[CollapseAudit] Batch {batch_idx+1} is empty; skipping.", flush=True)
                continue

            if isinstance(batch, dict):
                clips, labels = batch["video"], batch["label"]
            else:
                clips, labels = batch[0], batch[1]

            batch_size = labels.size(0)
            metas = _extract_batch_meta(batch, test_loader, seen_samples, batch_size)
            seen_samples += batch_size

            mask = torch.zeros_like(labels, dtype=torch.bool)
            for idx in target_indices_set:
                mask |= labels == idx

            if not mask.any():
                continue

            sel_indices = torch.nonzero(mask, as_tuple=False).squeeze(1)
            clips_t = clips[sel_indices].to(device, non_blocking=True)
            labels_t = labels[sel_indices]

            # B,T,C,H,W -> T,B,C,H,W
            clips_t = clips_t.permute(1, 0, 2, 3, 4).contiguous()

            functional.reset_net(model)
            outputs = model(clips_t)
            if isinstance(outputs, (tuple, list)):
                outputs = outputs[0]
            if outputs.ndim == 3:
                outputs = outputs.mean(0)

            probs = torch.softmax(outputs, dim=1)
            confs, preds = probs.max(dim=1)

            preds_np = preds.cpu().numpy()
            confs_np = confs.cpu().numpy()
            labels_np = labels_t.cpu().numpy()
            logits_np = outputs.detach().cpu().numpy()

            for k, orig_i in enumerate(sel_indices.tolist()):
                cls_idx = int(labels_np[k])
                cls_name = idx_to_name[cls_idx]
                meta_i = metas[orig_i] if metas is not None else None
                grp, vid_key = _parse_group_and_video(
                    meta_i, seen_samples - batch_size + orig_i, cls_idx, class_names
                )
                if grp is None:
                    grp = "no_meta"
                    vid_key = f"{cls_name}_idx_{seen_samples - batch_size + orig_i}"

                pred_c = int(preds_np[k])
                conf_c = float(confs_np[k])
                ok = int(pred_c == cls_idx)

                clip_stats[cls_idx][grp][1] += 1
                clip_stats[cls_idx][grp][0] += ok
                matched_clips_total += 1

                group_preds[cls_idx][grp].append(pred_c)
                group_confs[cls_idx][grp].append(conf_c)
                video_logits[cls_idx][(grp, vid_key)].append(logits_np[k])

            if (batch_idx + 1) % log_every == 0 or (num_batches and batch_idx + 1 == num_batches):
                elapsed = time.time() - start_time
                prog = f"{batch_idx+1}/{num_batches}" if num_batches else f"{batch_idx+1}"
                print(
                    f"[CollapseAudit] Batch {prog} | seen={seen_samples} | "
                    f"matched_collapse_clips={matched_clips_total} | elapsed={elapsed:.1f}s",
                    flush=True,
                )

    summary_rows = []
    all_groups = set()
    per_class_summary = {}

    print("\n================ COLLAPSE CLASSES GROUP SUMMARY ================", flush=True)
    for cls_idx, cls_name in resolved:
        c_stats = clip_stats[cls_idx]
        if not c_stats:
            print(f"[WARN] Class {cls_idx} ({cls_name}): 0 clips found in test_loader.", flush=True)
            per_class_summary[cls_idx] = {"name": cls_name, "clip_acc": 0.0, "video_acc": 0.0, "groups": {}}
            continue

        vid_stats = defaultdict(lambda: [0, 0])
        for (grp, vid_key), l_list in video_logits[cls_idx].items():
            mean_logit = np.mean(np.stack(l_list, axis=0), axis=0)
            pred_v = int(np.argmax(mean_logit))
            vid_stats[grp][1] += 1
            vid_stats[grp][0] += int(pred_v == cls_idx)

        groups_sorted = sorted(c_stats.keys())
        all_groups.update(groups_sorted)

        class_rows = []
        grp_dict = {}
        for g in groups_sorted:
            c_clip, n_clip = c_stats[g]
            c_vid, n_vid = vid_stats[g]
            clip_acc = 100.0 * c_clip / max(1, n_clip)
            vid_acc = 100.0 * c_vid / max(1, n_vid)
            mean_conf = float(np.mean(group_confs[cls_idx][g])) if group_confs[cls_idx][g] else 0.0

            wrong_preds = [p for p in group_preds[cls_idx][g] if p != cls_idx]
            top_wrong = max(set(wrong_preds), key=wrong_preds.count) if wrong_preds else -1
            top_wrong_name = f"{top_wrong}:{class_names[top_wrong]}" if top_wrong >= 0 else "-"

            row = (cls_idx, cls_name, g, c_clip, n_clip, clip_acc, c_vid, n_vid, vid_acc, mean_conf, top_wrong_name)
            summary_rows.append(row)
            class_rows.append(row)
            grp_dict[g] = {
                "clip_acc": clip_acc,
                "video_acc": vid_acc,
                "mean_conf": mean_conf,
                "top_wrong": top_wrong_name,
            }

        tot_clips = sum(v[1] for v in c_stats.values())
        cor_clips = sum(v[0] for v in c_stats.values())
        tot_vids = sum(v[1] for v in vid_stats.values())
        cor_vids = sum(v[0] for v in vid_stats.values())
        cls_clip_acc = 100.0 * cor_clips / max(1, tot_clips)
        cls_vid_acc = 100.0 * cor_vids / max(1, tot_vids)

        non_zero_groups = [g for g in groups_sorted if c_stats[g][0] > 0]
        print(
            f"  Class {cls_idx:2d} ({cls_name:22s}): clip={cor_clips}/{tot_clips} ({cls_clip_acc:4.1f}%) | "
            f"video={cor_vids}/{tot_vids} ({cls_vid_acc:4.1f}%) | active_groups={non_zero_groups}",
            flush=True,
        )

        per_class_summary[cls_idx] = {
            "name": cls_name,
            "clip_acc": cls_clip_acc,
            "video_acc": cls_vid_acc,
            "groups": grp_dict,
        }

        if save_per_class_csv:
            per_dir = plot_dir / "per_class"
            per_dir.mkdir(parents=True, exist_ok=True)
            with open(per_dir / f"{cls_idx:02d}_{cls_name}_groups.csv", "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "class_idx", "class_name", "group",
                    "correct_clips", "total_clips", "clip_acc_pct",
                    "correct_videos", "total_videos", "video_acc_pct",
                    "mean_conf", "top_wrong_class",
                ])
                for r in class_rows:
                    writer.writerow([
                        r[0], r[1], r[2], r[3], r[4], f"{r[5]:.2f}",
                        r[6], r[7], f"{r[8]:.2f}", f"{r[9]:.3f}", r[10],
                    ])

    summary_csv = plot_dir / "collapse_classes_group_summary.csv"
    with open(summary_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "class_idx", "class_name", "group",
            "correct_clips", "total_clips", "clip_acc_pct",
            "correct_videos", "total_videos", "video_acc_pct",
            "mean_conf", "top_wrong_class",
        ])
        for r in summary_rows:
            writer.writerow([
                r[0], r[1], r[2], r[3], r[4], f"{r[5]:.2f}",
                r[6], r[7], f"{r[8]:.2f}", f"{r[9]:.3f}", r[10],
            ])

    # Heatmap of clip accuracy across collapsed classes and groups
    groups_sorted_all = sorted(all_groups)
    if groups_sorted_all and resolved:
        mat = np.full((len(resolved), len(groups_sorted_all)), np.nan, dtype=float)
        y_labels = []
        for i, (cls_idx, cls_name) in enumerate(resolved):
            y_labels.append(f"{cls_idx}:{cls_name}")
            for j, g in enumerate(groups_sorted_all):
                if g in clip_stats[cls_idx]:
                    c_clip, n_clip = clip_stats[cls_idx][g]
                    mat[i, j] = 100.0 * c_clip / max(1, n_clip)

        fig, ax = plt.subplots(figsize=(max(8, len(groups_sorted_all) * 1.1), max(6, len(resolved) * 0.5)))
        im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
        ax.set_xticks(np.arange(len(groups_sorted_all)))
        ax.set_xticklabels(groups_sorted_all, rotation=45)
        ax.set_yticks(np.arange(len(resolved)))
        ax.set_yticklabels(y_labels)
        ax.set_xlabel("Test Group")
        ax.set_ylabel("Collapsed Class")
        ax.set_title("Collapsed Classes Clip Accuracy by Group (%)")
        fig.colorbar(im, ax=ax, label="Clip Accuracy (%)")
        plt.tight_layout()
        plt.savefig(plot_dir / "collapse_classes_group_heatmap.png", dpi=200)
        plt.close()

    total_elapsed = time.time() - start_time
    print(
        f"[CollapseAudit] Done in {total_elapsed:.1f}s | summary_csv={summary_csv}",
        flush=True,
    )

    if return_details:
        return {
            "summary_csv": str(summary_csv),
            "matched_clips": matched_clips_total,
            "classes": per_class_summary,
        }
    return str(summary_csv)
