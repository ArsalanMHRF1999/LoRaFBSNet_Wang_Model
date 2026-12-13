import os
from pathlib import Path
import cv2
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from src.utils.dataset_configs import baseline_configs
from src.utils.paths import JPG_ROOT, DATA_ROOT

def prepare_all_splits(splits=("train", "val", "test")):
    for split in splits:
        avi_split_dir = DATA_ROOT / split
        jpg_split_dir = JPG_ROOT / split
        print(f"Extracting {split}: {avi_split_dir} -> {jpg_split_dir}", flush=True)
        extract_avi_split_to_jpg(avi_split_dir, jpg_split_dir)
    print("Done extracting all splits.", flush=True)

def extract_avi_split_to_jpg(avi_split_dir: Path, jpg_split_dir: Path):
    """
    One-time offline conversion of <split>/<Class>/<video>.avi
    into <jpg_split_dir>/<Class>/<video_stem>/0001.jpg ...
    """
    jpg_split_dir.mkdir(parents=True, exist_ok=True)
    avi_files = sorted(avi_split_dir.glob("*/*.avi"))

    for avi_path in avi_files:
        rel_no_ext = avi_path.relative_to(avi_split_dir).with_suffix("")
        out_dir = jpg_split_dir / rel_no_ext
        done_marker = out_dir / ".done"
        if done_marker.exists():
            continue

        out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(avi_path))
        idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            idx += 1
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            Image.fromarray(frame_rgb).save(out_dir / f"{idx:04d}.jpg", quality=95)
        cap.release()

        if idx > 0:
            done_marker.write_text(str(idx))


class UCF101JpgClips(Dataset):
    """
    Reads pre-extracted %04d.jpg frames and samples clips of `frames_per_clip`
    with `step_between_clips` stride.
    """
    def __init__(
        self,
        jpg_root: str | Path,
        frames_per_clip: int = 16,
        step_between_clips: int = 16,
        train: bool = True,
    ):
        self.jpg_root = Path(jpg_root)
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        self.train = train

        classes = sorted([p.name for p in self.jpg_root.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        self.resize_prim = transforms.Resize(baseline_configs["primary_resize_size"], antialias=True)
        self.crop_size = baseline_configs["crop_size"]
        self.resize_final = transforms.Resize(baseline_configs["resize_size"], antialias=True)
        self.normalize = transforms.Normalize(
            mean=baseline_configs["mean"],
            std=baseline_configs["std"],
        )

        # Build clip index: (video_dir, start_frame_1based, label)
        self.clips = []
        span = (frames_per_clip - 1) * step_between_clips + 1

        for cls_name in classes:
            label = self.class_to_idx[cls_name]
            for vid_dir in sorted((self.jpg_root / cls_name).iterdir()):
                if not vid_dir.is_dir():
                    continue
                frame_files = sorted(vid_dir.glob("*.jpg"))
                n_frames = len(frame_files)
                if n_frames < span:
                    continue
                for start in range(1, n_frames - span + 2, step_between_clips):
                    self.clips.append((vid_dir, start, label))

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, idx):
        vid_dir, start, label = self.clips[idx]
        frame_indices = [start + i * self.step_between_clips for i in range(self.frames_per_clip)]

        frames = []
        for f_idx in frame_indices:
            img_path = vid_dir / f"{f_idx:04d}.jpg"
            with Image.open(img_path) as img:
                t = transforms.functional.pil_to_tensor(img).to(torch.float32) / 255.0
            frames.append(t)

        # (T, C, H, W)
        clip = torch.stack(frames, dim=0)
        clip = self.resize_prim(clip)

        _, _, h, w = clip.shape
        th, tw = self.crop_size
        if self.train:
            i, j, ch, cw = transforms.RandomCrop.get_params(clip, output_size=(th, tw))
        else:
            i = max(0, (h - th) // 2)
            j = max(0, (w - tw) // 2)
            ch, cw = th, tw

        clip = transforms.functional.crop(clip, i, j, ch, cw)
        clip = self.resize_final(clip)
        clip = self.normalize(clip)

        return clip, label