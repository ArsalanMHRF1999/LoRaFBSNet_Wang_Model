# from collections import defaultdict
# from pathlib import Path
# import random
# import re
# import torch
# from torch.utils.data import Dataset
# import torchvision.transforms as transforms
# from decord import VideoReader, cpu
# from src.utils.dataset_configs import baseline_configs
# from src.utils.paths import DATA_ROOT

# _GROUP_RE = re.compile(r"_g(\d+)_")


# def load_class_index(class_ind_path: str | Path) -> dict[str, int]:
#     """Maps UCF101 class name -> 0-based class index using classInd.txt."""
#     class_to_idx: dict[str, int] = {}
#     with open(class_ind_path, "r", encoding="utf-8") as f:
#         for line in f:
#             parts = line.strip().split()
#             if len(parts) >= 2:
#                 class_to_idx[parts[1]] = int(parts[0]) - 1
#     return class_to_idx


# def build_combined_video_index(
#     video_root: Path,
#     subdirs: tuple[str, ...] = ("train", "val", "test"),
# ) -> tuple[dict[str, Path], dict[str, Path]]:
#     """
#     Indexes .avi files across train/val/test without copying them.
#     Returns:
#       rel_index:  "<ClassName>/<clip>.avi" -> Path
#       name_index: "<clip>.avi" -> Path (fallback)
#     """
#     rel_index: dict[str, Path] = {}
#     name_index: dict[str, Path] = {}

#     for sub in subdirs:
#         sub_dir = video_root / sub
#         if not sub_dir.exists():
#             continue
#         for avi_path in sub_dir.rglob("*.avi"):
#             rel_key = avi_path.relative_to(sub_dir).as_posix()
#             rel_index.setdefault(rel_key, avi_path)
#             name_index.setdefault(avi_path.name, avi_path)

#     return rel_index, name_index


# def extract_video_group(avi_path: Path) -> str:
#     match = _GROUP_RE.search(avi_path.stem)
#     return match.group(1) if match else avi_path.stem


# def split_samples_by_group(
#     samples: list[tuple[Path, int]],
#     val_ratio: float = 0.15,
#     seed: int = 42,
# ) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
#     """
#     Splits (avi_path, label) pairs into disjoint train/val sets grouped by
#     (label, group_id) so clips from the same UCF101 group never leak.
#     """
#     rng = random.Random(seed)
#     buckets: dict[int, dict[str, list[tuple[Path, int]]]] = defaultdict(
#         lambda: defaultdict(list)
#     )

#     for avi_path, label in samples:
#         group_id = extract_video_group(avi_path)
#         buckets[label][group_id].append((avi_path, label))

#     train_samples: list[tuple[Path, int]] = []
#     val_samples: list[tuple[Path, int]] = []

#     for label in sorted(buckets.keys()):
#         groups = sorted(buckets[label].keys())
#         rng.shuffle(groups)
#         n_val_groups = max(1, round(len(groups) * val_ratio)) if len(groups) > 1 else 0
#         val_group_set = set(groups[:n_val_groups])

#         for group_id in groups:
#             target = val_samples if group_id in val_group_set else train_samples
#             target.extend(buckets[label][group_id])

#     return train_samples, val_samples


# class UCF101DecordDataset(Dataset):
#     def __init__(
#         self,
#         split_file: str | Path,
#         class_ind_file: str | Path,
#         video_root: str | Path = DATA_ROOT,
#         subdirs: tuple[str, ...] = ("train", "val", "test"),
#         frames_per_clip: int = 16,
#         step_between_clips: int = 16,
#         train: bool = True,
#         strict_missing: bool = False,
#         samples: list[tuple[Path, int]] | None = None,
#         video_index: tuple[dict[str, Path], dict[str, Path]] | None = None,
#     ):
#         self.video_root = Path(video_root)
#         self.split_file = Path(split_file)
#         self.class_ind_file = Path(class_ind_file)
#         self.frames_per_clip = frames_per_clip
#         self.step_between_clips = step_between_clips
#         self.train = train

#         self.class_to_idx = load_class_index(self.class_ind_file)
#         self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
#         self.classes = [self.idx_to_class[i] for i in sorted(self.idx_to_class)]

#         self.missing: list[str] = []

#         if samples is not None:
#             self.samples = list(samples)
#         else:
#             rel_index, name_index = (
#                 video_index
#                 if video_index is not None
#                 else build_combined_video_index(self.video_root, subdirs)
#             )

#             self.samples = []
#             with open(self.split_file, "r", encoding="utf-8") as f:
#                 for raw_line in f:
#                     line = raw_line.strip()
#                     if not line:
#                         continue
#                     tokens = line.split()
#                     rel_key = Path(tokens[0]).as_posix()
#                     class_name = rel_key.split("/")[0]

#                     if class_name not in self.class_to_idx:
#                         raise ValueError(
#                             f"Class '{class_name}' not in {self.class_ind_file}"
#                         )

#                     label = self.class_to_idx[class_name]
#                     if len(tokens) >= 2:
#                         split_label = int(tokens[1]) - 1
#                         if split_label != label:
#                             raise ValueError(
#                                 f"Label mismatch for {rel_key}: split={split_label}, "
#                                 f"classInd={label}"
#                             )

#                     avi_path = rel_index.get(rel_key) or name_index.get(
#                         Path(rel_key).name
#                     )
#                     if avi_path is None:
#                         self.missing.append(rel_key)
#                         if strict_missing:
#                             raise FileNotFoundError(
#                                 f"Missing video in combined index: {rel_key}"
#                             )
#                         continue

#                     self.samples.append((avi_path, label))

#         self.resize_prim = transforms.Resize(
#             baseline_configs["primary_resize_size"], antialias=True
#         )
#         self.crop_size = baseline_configs["crop_size"]
#         self.resize_final = transforms.Resize(
#             baseline_configs["resize_size"], antialias=True
#         )
#         self.normalize = transforms.Normalize(
#             mean=baseline_configs["mean"],
#             std=baseline_configs["std"],
#         )

#     def __len__(self) -> int:
#         return len(self.samples)

#     def __getitem__(self, idx: int):
#         avi_path, label = self.samples[idx]
#         vr = VideoReader(str(avi_path), ctx=cpu(0))
#         num_frames = len(vr)

#         span = (self.frames_per_clip - 1) * self.step_between_clips + 1
#         if num_frames >= span:
#             max_start = num_frames - span
#             start = random.randint(0, max_start) if self.train else max_start // 2
#             indices = [
#                 start + i * self.step_between_clips
#                 for i in range(self.frames_per_clip)
#             ]
#         else:
#             indices = (
#                 torch.linspace(0, max(0, num_frames - 1), steps=self.frames_per_clip)
#                 .long()
#                 .tolist()
#             )

#         frames = torch.from_numpy(vr.get_batch(indices).asnumpy())
#         clip = frames.permute(0, 3, 1, 2).to(torch.float32) / 255.0

#         clip = self.resize_prim(clip)
#         _, _, h, w = clip.shape
#         th, tw = self.crop_size
#         if self.train:
#             i, j, ch, cw = transforms.RandomCrop.get_params(
#                 clip, output_size=(th, tw)
#             )
#         else:
#             i = max(0, (h - th) // 2)
#             j = max(0, (w - tw) // 2)
#             ch, cw = th, tw

#         clip = transforms.functional.crop(clip, i, j, ch, cw)
#         clip = self.resize_final(clip)
#         clip = self.normalize(clip)

#         return clip, label


# def create_train_val_test_datasets(
#     train_split_file: str | Path,
#     test_split_file: str | Path,
#     class_ind_file: str | Path,
#     video_root: str | Path = DATA_ROOT,
#     subdirs: tuple[str, ...] = ("train", "val", "test"),
#     val_ratio: float = 0.15,
#     seed: int = 42,
#     frames_per_clip: int = 16,
#     step_between_clips: int = 16,
#     strict_missing: bool = False,
# ):
#     video_index = build_combined_video_index(Path(video_root), subdirs)

#     full_train = UCF101DecordDataset(
#         split_file=train_split_file,
#         class_ind_file=class_ind_file,
#         video_root=video_root,
#         subdirs=subdirs,
#         frames_per_clip=frames_per_clip,
#         step_between_clips=step_between_clips,
#         train=True,
#         strict_missing=strict_missing,
#         video_index=video_index,
#     )
#     train_samples, val_samples = split_samples_by_group(
#         full_train.samples, val_ratio=val_ratio, seed=seed
#     )

#     train_dataset = UCF101DecordDataset(
#         split_file=train_split_file,
#         class_ind_file=class_ind_file,
#         video_root=video_root,
#         subdirs=subdirs,
#         frames_per_clip=frames_per_clip,
#         step_between_clips=step_between_clips,
#         train=True,
#         strict_missing=strict_missing,
#         samples=train_samples,
#     )
#     val_dataset = UCF101DecordDataset(
#         split_file=train_split_file,
#         class_ind_file=class_ind_file,
#         video_root=video_root,
#         subdirs=subdirs,
#         frames_per_clip=frames_per_clip,
#         step_between_clips=step_between_clips,
#         train=False,
#         strict_missing=strict_missing,
#         samples=val_samples,
#     )
#     test_dataset = UCF101DecordDataset(
#         split_file=test_split_file,
#         class_ind_file=class_ind_file,
#         video_root=video_root,
#         subdirs=subdirs,
#         frames_per_clip=frames_per_clip,
#         step_between_clips=step_between_clips,
#         train=False,
#         strict_missing=strict_missing,
#         video_index=video_index,
#     )
#     return train_dataset, val_dataset, test_dataset

from collections import defaultdict
from pathlib import Path
import random
import re
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from decord import VideoReader, cpu
from src.utils.dataset_configs import baseline_configs
from src.utils.paths import DATA_ROOT

_GROUP_RE = re.compile(r"_g(\d+)_")


def load_class_index(class_ind_path: str | Path) -> dict[str, int]:
    """Maps UCF101 class name -> 0-based class index using classInd.txt."""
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


def extract_video_group(avi_path: Path) -> str:
    match = _GROUP_RE.search(avi_path.stem)
    return match.group(1) if match else avi_path.stem


def split_samples_by_group(
    samples: list[tuple[Path, int]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """
    Splits (avi_path, label) pairs into disjoint train/val sets grouped by
    (label, group_id) so clips from the same UCF101 group never leak.
    """
    rng = random.Random(seed)
    buckets: dict[int, dict[str, list[tuple[Path, int]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for avi_path, label in samples:
        group_id = extract_video_group(avi_path)
        buckets[label][group_id].append((avi_path, label))

    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []

    for label in sorted(buckets.keys()):
        groups = sorted(buckets[label].keys())
        rng.shuffle(groups)
        n_val_groups = max(1, round(len(groups) * val_ratio)) if len(groups) > 1 else 0
        val_group_set = set(groups[:n_val_groups])

        for group_id in groups:
            target = val_samples if group_id in val_group_set else train_samples
            target.extend(buckets[label][group_id])

    return train_samples, val_samples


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
        samples: list[tuple[Path, int]] | None = None,
        video_index: tuple[dict[str, Path], dict[str, Path]] | None = None,
    ):
        self.video_root = Path(video_root)
        self.split_file = Path(split_file)
        self.class_ind_file = Path(class_ind_file)
        self.frames_per_clip = frames_per_clip
        self.step_between_clips = step_between_clips
        self.train = train

        self.class_to_idx = load_class_index(self.class_ind_file)
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.classes = [self.idx_to_class[i] for i in sorted(self.idx_to_class)]

        self.missing: list[str] = []

        if samples is not None:
            self.samples = list(samples)
        else:
            rel_index, name_index = (
                video_index
                if video_index is not None
                else build_combined_video_index(self.video_root, subdirs)
            )

            self.samples = []
            with open(self.split_file, "r", encoding="utf-8") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line:
                        continue
                    tokens = line.split()
                    rel_key = Path(tokens[0]).as_posix()
                    class_name = rel_key.split("/")[0]

                    if class_name not in self.class_to_idx:
                        raise ValueError(
                            f"Class '{class_name}' not in {self.class_ind_file}"
                        )

                    label = self.class_to_idx[class_name]
                    if len(tokens) >= 2:
                        split_label = int(tokens[1]) - 1
                        if split_label != label:
                            raise ValueError(
                                f"Label mismatch for {rel_key}: split={split_label}, "
                                f"classInd={label}"
                            )

                    avi_path = rel_index.get(rel_key) or name_index.get(
                        Path(rel_key).name
                    )
                    if avi_path is None:
                        self.missing.append(rel_key)
                        if strict_missing:
                            raise FileNotFoundError(
                                f"Missing video in combined index: {rel_key}"
                            )
                        continue

                    self.samples.append((avi_path, label))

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

    def __getitem__(self, idx: int):
        avi_path, label = self.samples[idx]
        vr = VideoReader(str(avi_path), ctx=cpu(0))
        num_frames = len(vr)

        # FIX: same protocol as the pretraining (torchvision UCF101):
        # a clip = `frames_per_clip` CONSECUTIVE frames, and `step_between_clips`
        # is only the distance between clip START positions (not between frames).
        F, STEP = self.frames_per_clip, self.step_between_clips
        n_clips = (num_frames - F) // STEP + 1
        if n_clips > 0:
            k = random.randrange(n_clips) if self.train else n_clips // 2
            start = k * STEP
            indices = list(range(start, start + F))
        else:  # video shorter than one clip
            indices = (
                torch.linspace(0, max(0, num_frames - 1), steps=F)
                .long()
                .tolist()
            )

        frames = torch.from_numpy(vr.get_batch(indices).asnumpy())
        clip = frames.permute(0, 3, 1, 2).to(torch.float32) / 255.0

        clip = self.resize_prim(clip)
        _, _, h, w = clip.shape
        th, tw = self.crop_size
        if self.train:
            i, j, ch, cw = transforms.RandomCrop.get_params(
                clip, output_size=(th, tw)
            )
        else:
            i = max(0, (h - th) // 2)
            j = max(0, (w - tw) // 2)
            ch, cw = th, tw

        clip = transforms.functional.crop(clip, i, j, ch, cw)
        clip = self.resize_final(clip)
        clip = self.normalize(clip)

        return clip, label


def create_train_val_test_datasets(
    train_split_file: str | Path,
    test_split_file: str | Path,
    class_ind_file: str | Path,
    video_root: str | Path = DATA_ROOT,
    subdirs: tuple[str, ...] = ("train", "val", "test"),
    val_ratio: float = 0.15,
    seed: int = 42,
    frames_per_clip: int = 16,
    step_between_clips: int = 16,
    strict_missing: bool = False,
):
    video_index = build_combined_video_index(Path(video_root), subdirs)

    full_train = UCF101DecordDataset(
        split_file=train_split_file,
        class_ind_file=class_ind_file,
        video_root=video_root,
        subdirs=subdirs,
        frames_per_clip=frames_per_clip,
        step_between_clips=step_between_clips,
        train=True,
        strict_missing=strict_missing,
        video_index=video_index,
    )
    train_samples, val_samples = split_samples_by_group(
        full_train.samples, val_ratio=val_ratio, seed=seed
    )

    train_dataset = UCF101DecordDataset(
        split_file=train_split_file,
        class_ind_file=class_ind_file,
        video_root=video_root,
        subdirs=subdirs,
        frames_per_clip=frames_per_clip,
        step_between_clips=step_between_clips,
        train=True,
        strict_missing=strict_missing,
        samples=train_samples,
    )
    val_dataset = UCF101DecordDataset(
        split_file=train_split_file,
        class_ind_file=class_ind_file,
        video_root=video_root,
        subdirs=subdirs,
        frames_per_clip=frames_per_clip,
        step_between_clips=step_between_clips,
        train=False,
        strict_missing=strict_missing,
        samples=val_samples,
    )
    test_dataset = UCF101DecordDataset(
        split_file=test_split_file,
        class_ind_file=class_ind_file,
        video_root=video_root,
        subdirs=subdirs,
        frames_per_clip=frames_per_clip,
        step_between_clips=step_between_clips,
        train=False,
        strict_missing=strict_missing,
        video_index=video_index,
    )
    return train_dataset, val_dataset, test_dataset