from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from decord import VideoReader, cpu
from src.utils.dataset_configs import baseline_configs


class DecordUCF101Dataset(Dataset):
    """
    Reads .avi files directly from /kaggle/input without writing JPGs
    and without caching full videos in RAM.
    """
    def __init__(
        self,
        split_dir: str | Path,
        frames_per_clip: int = 16,
        step_between_clips: int = 16,
        train: bool = True,
        clips_per_video: int | None = None,
    ):
        self.split_dir = Path(split_dir)
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        self.train = train
        self.clips_per_video = clips_per_video

        classes = sorted([p.name for p in self.split_dir.iterdir() if p.is_dir()])
        self.class_to_idx = {c: i for i, c in enumerate(classes)}

        self.samples = []
        for cls_name in classes:
            label = self.class_to_idx[cls_name]
            for avi_path in sorted((self.split_dir / cls_name).glob("*.avi")):
                self.samples.append((avi_path, label))

        self.resize_prim = transforms.Resize(baseline_configs["primary_resize_size"], antialias=True)
        self.crop_size = baseline_configs["crop_size"]
        self.resize_final = transforms.Resize(baseline_configs["resize_size"], antialias=True)
        self.normalize = transforms.Normalize(
            mean=baseline_configs["mean"],
            std=baseline_configs["std"],
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        avi_path, label = self.samples[idx]
        vr = VideoReader(str(avi_path), ctx=cpu(0))
        num_frames = len(vr)

        # Pick start frame
        span = (self.frames_per_clip - 1) * self.step_between_clips + 1
        if num_frames >= span:
            max_start = num_frames - span
            start = random.randint(0, max_start) if self.train else max_start // 2
            indices = [start + i * self.step_between_clips for i in range(self.frames_per_clip)]
        else:
            # Uniformly sample or clamp if video is shorter than span
            indices = torch.linspace(0, max(0, num_frames - 1), steps=self.frames_per_clip).long().tolist()

        # (T, H, W, C) uint8 -> (T, C, H, W) float32 in [0, 1]
        frames = torch.from_numpy(vr.get_batch(indices).asnumpy())
        clip = frames.permute(0, 3, 1, 2).to(torch.float32) / 255.0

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