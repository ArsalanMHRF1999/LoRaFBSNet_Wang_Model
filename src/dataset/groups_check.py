import re
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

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