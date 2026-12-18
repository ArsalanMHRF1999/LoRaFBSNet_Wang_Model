from pathlib import Path
import random
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from decord import VideoReader, cpu
from src.utils.dataset_configs import baseline_configs

DATA_ROOT = Path("/kaggle/input/datasets/matthewjansen/ucf101-action-recognition")
ANNOTATION_ROOT = Path("/kaggle/working/annotations")


def load_class_index(class_ind_path: str | Path) -> dict[str, int]:
    class_to_idx: dict[str, int] = {}
    with open(class_ind_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                class_to_idx[parts[1]] = int(parts[0]) - 1
    return class_to_idx


def build_combined_video_index(
    video_root: Path,
    subdirs: tuple[str, ...] = ("train", "val", "test"),
) -> tuple[dict[str, Path], dict[str, Path]]:
    """
    Indexes .avi files across train/val/test without copying them.
    Returns:
      rel_index:  "<ClassName>/<clip>.avi" -> Path
      name_index: "<clip>.avi" -> Path (fallback)
    """
    rel_index: dict[str, Path] = {}
    name_index: dict[str, Path] = {}

    for sub in subdirs:
        sub_dir = video_root / sub
        if not sub_dir.exists():
            continue
        for avi_path in sub_dir.rglob("*.avi"):
            rel_key = avi_path.relative_to(sub_dir).as_posix()
            rel_index.setdefault(rel_key, avi_path)
            name_index.setdefault(avi_path.name, avi_path)

    return rel_index, name_index

class UCF101DecordDataset(Dataset):
    def __init__(
        self,
        split_file: str | Path,
        class_ind_file: str | Path,
        video_root: str | Path = DATA_ROOT,
        subdirs: tuple[str, ...] = ("train", "val", "test"),
        frames_per_clip: int = 16,
        step_between_clips: int = 16,
        train: bool = True,
        strict_missing: bool = False,
    ):
        self.video_root = Path(video_root)
        self.split_file = Path(split_file)
        self.class_ind_file = Path(class_ind_file)
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        self.train = train

        self.class_to_idx = load_class_index(self.class_ind_file)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}

        rel_index, name_index = build_combined_video_index(self.video_root, subdirs)

        self.samples: list[tuple[Path, int]] = []
        self.missing: list[str] = []

        with open(self.split_file, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                tokens = line.split()
                rel_key = Path(tokens[0]).as_posix()
                class_name = rel_key.split("/")[0]

                if class_name not in self.class_to_idx:
                    raise ValueError(f"Class '{class_name}' not in {self.class_ind_file}")

                label = self.class_to_idx[class_name]
                if len(tokens) >= 2:
                    split_label = int(tokens[1]) - 1
                    if split_label != label:
                        raise ValueError(
                            f"Label mismatch for {rel_key}: split={split_label}, classInd={label}"
                        )

                avi_path = rel_index.get(rel_key) or name_index.get(Path(rel_key).name)
                if avi_path is None:
                    self.missing.append(rel_key)
                    if strict_missing:
                        raise FileNotFoundError(f"Missing video in combined index: {rel_key}")
                    continue

                self.samples.append((avi_path, label))

        self.resize_prim = transforms.Resize(baseline_configs["primary_resize_size"], antialias=True)
        self.crop_size = baseline_configs["crop_size"]
        self.resize_final = transforms.Resize(baseline_configs["resize_size"], antialias=True)
        self.normalize = transforms.Normalize(
            mean=baseline_configs["mean"],
            std=baseline_configs["std"],
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        avi_path, label = self.samples[idx]
        vr = VideoReader(str(avi_path), ctx=cpu(0))
        num_frames = len(vr)

        span = (self.frames_per_clip - 1) * self.step_between_clips + 1
        if num_frames >= span:
            max_start = num_frames - span
            start = random.randint(0, max_start) if self.train else max_start // 2
            indices = [start + i * self.step_between_clips for i in range(self.frames_per_clip)]
        else:
            indices = torch.linspace(0, max(0, num_frames - 1), steps=self.frames_per_clip).long().tolist()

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