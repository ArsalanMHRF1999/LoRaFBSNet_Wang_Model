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