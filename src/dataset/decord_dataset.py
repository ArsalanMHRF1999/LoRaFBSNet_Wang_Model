from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from decord import VideoReader, cpu
from src.utils.dataset_configs import baseline_configs
from src.utils.paths import DATA_ROOT


def load_class_index(class_ind_path: str | Path) -> dict[str, int]:
    """Maps UCF101 class name -> 0-based class index using classInd.txt."""
    class_to_idx: dict[str, int] = {}
    with open(class_ind_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                idx_1_based = int(parts[0])
                class_name = parts[1]
                class_to_idx[class_name] = idx_1_based - 1
    return class_to_idx


class UCF101DecordDataset(Dataset):
    """
    Reads .avi files directly from DATA_ROOT using a split list
    (e.g., trainlist01.txt / testlist01.txt) and classInd.txt from ANNOTATION_ROOT.
    """

    def __init__(
        self,
        split_file: str | Path,
        class_ind_file: str | Path,
        video_root: str | Path = DATA_ROOT,
        frames_per_clip: int = 16,
        step_between_clips: int = 16,
        train: bool = True,
        clips_per_video: int | None = None,
    ):
        self.video_root = Path(video_root)
        self.split_file = Path(split_file)
        self.class_ind_file = Path(class_ind_file)
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        self.train = train
        self.clips_per_video = clips_per_video

        self.class_to_idx = load_class_index(self.class_ind_file)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        self.samples: list[tuple[Path, int]] = []
        with open(self.split_file, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                tokens = line.split()
                rel_path = Path(tokens[0])
                class_name = rel_path.parts[0]

                if class_name not in self.class_to_idx:
                    raise ValueError(
                        f"Class '{class_name}' not found in {self.class_ind_file}"
                    )

                label = self.class_to_idx[class_name]
                if len(tokens) >= 2:
                    split_label = int(tokens[1]) - 1
                    if split_label != label:
                        raise ValueError(
                            f"Label mismatch for {tokens[0]}: split has {split_label}, "
                            f"classInd has {label}"
                        )

                self.samples.append((self.video_root / rel_path, label))

        self.resize_prim = transforms.Resize(
            baseline_configs["primary_resize_size"], antialias=True
        )
        self.crop_size = baseline_configs["crop_size"]
        self.resize_final = transforms.Resize(
            baseline_configs["resize_size"], antialias=True
        )
        self.normalize = transforms.Normalize(
            mean=baseline_configs["mean"],
            std=baseline_configs["std"],
        )

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_frame_indices(self, num_frames: int) -> list[int]:
        span = (self.frames_per_clip - 1) * self.step_between_clips + 1
        if num_frames >= span:
            max_start = num_frames - span
            start = random.randint(0, max_start) if self.train else max_start // 2
            return [
                start + i * self.step_between_clips
                for i in range(self.frames_per_clip)
            ]
        return (
            torch.linspace(0, max(0, num_frames - 1), steps=self.frames_per_clip)
            .long()
            .tolist()
        )

    def __getitem__(self, idx: int):
        avi_path, label = self.samples[idx]
        vr = VideoReader(str(avi_path), ctx=cpu(0))
        num_frames = len(vr)

        indices = self._sample_frame_indices(num_frames)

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