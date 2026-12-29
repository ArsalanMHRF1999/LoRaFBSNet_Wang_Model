import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
import torch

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



def eval_by_group(model, test_loader, idx_to_class, device, target_class="Basketball"):
    model.eval()
    clip_stats = defaultdict(lambda: [0, 0])          # group -> [correct, total]
    video_logits = defaultdict(list)                  # (class_name, group, video_key) -> list[logits]
    video_labels = {}

    class_to_idx = {v: k for k, v in idx_to_class.items()}
    target_idx = class_to_idx.get(target_class)

    with torch.no_grad():
        for batch in test_loader:
            if isinstance(batch, (tuple, list)):
                x, y = batch[0], batch[1]
                paths = batch[2] if len(batch) > 2 else None
            else:
                x, y = batch["video"], batch["label"]
                paths = batch.get("path") or batch.get("video_path")

            x = x.to(device)
            if hasattr(model, "reset"):
                model.reset()
            out = model(x)
            logits = (out[0] if isinstance(out, (tuple, list)) else out).detach().cpu()
            preds = logits.argmax(dim=-1)

            for i in range(len(y)):
                lbl = int(y[i].item())
                pred = int(preds[i].item())
                cls_name = idx_to_class[lbl]

                p_str = str(paths[i]) if paths is not None else ""
                m = re.search(r"_g(\d+)_c(\d+)", p_str)
                grp = f"g{m.group(1)}" if m else "unknown"
                vid_key = f"{cls_name}/{grp}_c{m.group(2)}" if m else f"{cls_name}_{i}"

                clip_stats[grp][1] += 1
                if pred == lbl:
                    clip_stats[grp][0] += 1

                video_logits[(cls_name, grp, vid_key)].append(logits[i])
                video_labels[(cls_name, grp, vid_key)] = lbl

    print("=== Overall Clip Accuracy (test) ===")
    tot_c = sum(v[0] for v in clip_stats.values())
    tot_n = sum(v[1] for v in clip_stats.values())
    print(f"Clip Acc: {tot_c}/{tot_n} = {100 * tot_c / max(1, tot_n):.2f}%")

    vid_c, vid_n = 0, 0
    target_grp_vid = defaultdict(lambda: [0, 0])
    for (cls_name, grp, vid_key), l_list in video_logits.items():
        mean_logit = torch.stack(l_list).mean(dim=0)
        pred_v = int(mean_logit.argmax().item())
        lbl_v = video_labels[(cls_name, grp, vid_key)]
        vid_n += 1
        ok = int(pred_v == lbl_v)
        vid_c += ok
        if cls_name == target_class:
            target_grp_vid[grp][0] += ok
            target_grp_vid[grp][1] += 1

    print(f"Video-level Acc (mean logits): {vid_c}/{vid_n} = {100 * vid_c / max(1, vid_n):.2f}%")

    if target_idx is not None:
        print(f"\n=== {target_class} Video-level Acc by Group ===")
        for grp in sorted(target_grp_vid):
            c, n = target_grp_vid[grp]
            print(f"  {grp}: {c}/{n} ({100 * c / max(1, n):.1f}%)")