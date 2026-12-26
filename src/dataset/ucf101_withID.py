from pathlib import Path
import os
import re

import torch
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms

from src.utils.dataset_configs import (
    BATCH_SIZE,
    FRAMES_PER_CLIP,
    NUM_WORKERS,
    STEP_BETWEEN_CLIPS,
)
from src.utils.paths import (
    DATA_ROOT,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
)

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
    video_root = Path(video_root)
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


def materialize_combined_ucf101_root(
    data_root: str | Path,
    split_file: str | Path,
    class_ind_file: str | Path,
    combined_root: str | Path = "/kaggle/working/ucf101_combined_cache",
    subdirs: tuple[str, ...] = ("train", "val", "test"),
    clean_existing: bool = True,
) -> Path:
    """
    Links train/val/test videos into <combined_root>/<ClassName>/<clip>.avi
    so torchvision.datasets.UCF101 (UCF101WithVideoID) can read them directly.
    """
    data_root = Path(data_root)
    combined_root = Path(combined_root)
    if clean_existing and combined_root.exists():
        import shutil
        shutil.rmtree(combined_root)
    combined_root.mkdir(parents=True, exist_ok=True)

    class_to_idx = load_class_index(class_ind_file)
    rel_index, name_index = build_combined_video_index(data_root, subdirs=subdirs)

    if not rel_index:
        for avi_path in data_root.rglob("*.avi"):
            rel_key = avi_path.relative_to(data_root).as_posix()
            rel_index.setdefault(rel_key, avi_path)
            name_index.setdefault(avi_path.name, avi_path)

    split_entries: list[str] = []
    with open(split_file, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                split_entries.append(raw.split()[0].replace("\\", "/"))

    for rel_entry in split_entries:
        src_path = rel_index.get(rel_entry) or name_index.get(Path(rel_entry).name)
        if src_path is None:
            continue
        class_name = Path(rel_entry).parts[0] if "/" in rel_entry else src_path.parent.name
        if class_name not in class_to_idx:
            continue
        dst_path = combined_root / class_name / src_path.name
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        if not dst_path.exists() and not dst_path.is_symlink():
            os.symlink(src_path, dst_path)

    return combined_root


class UCF101WithVideoID(torchvision.datasets.UCF101):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.skipped_indices = []

    def __getitem__(self, idx):
        try:
            video, audio, info, video_idx = self.video_clips.get_clip(idx)
            label = self.samples[self.indices[video_idx]][1]
            if self.transform is not None:
                video = self.transform(video)
            return video, label, idx
        except Exception as e:
            self.skipped_indices.append((idx, type(e).__name__, str(e)))
            return None


def safe_collate(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        return None
    videos, labels, indices = zip(*batch)
    return (
        torch.stack(videos, dim=0),
        torch.tensor(labels, dtype=torch.long),
        torch.tensor(indices, dtype=torch.long),
    )


def create_test_loaders(
    data_root=DATA_ROOT,
    annotation_path=TRAIN_SPLIT_FILE,
    frames_per_clip=FRAMES_PER_CLIP,
    step_between_clips=STEP_BETWEEN_CLIPS,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS,
    subdirs=("train", "val", "test"),
    combined_root="/kaggle/working/ucf101_combined_cache",
    train: bool = False,
):
    annotation_path = Path(annotation_path)
    if annotation_path.is_file():
        split_file = annotation_path
        annotation_dir = annotation_path.parent
    else:
        annotation_dir = annotation_path
        split_name = "trainlist01.txt" if train else "testlist01.txt"
        split_file = annotation_dir / split_name

    class_ind_file = annotation_dir / "classInd.txt"
    if combined_root is None:
            suffix = "train" if train else "test"
            combined_root = f"/kaggle/working/ucf101_combined_cache_{suffix}"

    effective_root = materialize_combined_ucf101_root(
        data_root=data_root,
        split_file=split_file,
        class_ind_file=class_ind_file,
        combined_root=combined_root,
        subdirs=subdirs,
    )

    test_transform = transforms.Compose([
        transforms.Lambda(lambda v: v.permute(0, 3, 1, 2)),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Resize((256, 340), antialias=True),
        transforms.CenterCrop((256, 256)),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    test_set = UCF101WithVideoID(
        root=effective_root,
        annotation_path=annotation_dir,
        frames_per_clip=frames_per_clip,
        step_between_clips=step_between_clips,
        fold=1,
        train=train,
        transform=test_transform,
    )

    if len(test_set.video_clips.cumulative_sizes) == 0:
        raise RuntimeError(
            f"Empty VideoClips for UCF101WithVideoID. effective_root={effective_root}, "
            f"annotation_dir={annotation_dir}, samples={len(test_set.samples)}, indices={len(test_set.indices)}"
        )

    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=safe_collate,
    )
    return test_set, test_loader