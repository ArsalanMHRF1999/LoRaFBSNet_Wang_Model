from pathlib import Path
from torch.utils.data import DataLoader

from src.dataset.decord_dataset import (
    UCF101DecordDataset,
    build_combined_video_index,
    split_samples_by_group,
)
from src.utils.dataset_configs import (
    BATCH_SIZE,
    FRAMES_PER_CLIP,
    NUM_WORKERS,
    STEP_BETWEEN_CLIPS,
)
from src.utils.paths import (
    CLASS_IND,
    DATA_ROOT,
    SPLIT_ROOT,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
    VIDEO_SUBDIRS,
)

_CACHED_VIDEO_INDEX: tuple[dict[str, Path], dict[str, Path]] | None = None


def _resolve_data_root() -> Path:
    root = Path(DATA_ROOT)
    nested = root / "UCF-101"
    return nested if nested.is_dir() else root


def _get_video_index() -> tuple[dict[str, Path], dict[str, Path]]:
    global _CACHED_VIDEO_INDEX
    if _CACHED_VIDEO_INDEX is None:
        _CACHED_VIDEO_INDEX = build_combined_video_index(
            _resolve_data_root(),
            skip_zero_byte=True,
        )
    return _CACHED_VIDEO_INDEX


def _resolve_split_files() -> tuple[Path, Path]:
    split_root = Path(SPLIT_ROOT)
    train_path = Path(TRAIN_SPLIT_FILE) if TRAIN_SPLIT_FILE else split_root / "trainlist01.txt"
    if train_path.is_dir():
        train_path = train_path / "trainlist01.txt"

    test_path = Path(TEST_SPLIT_FILE) if TEST_SPLIT_FILE else train_path.parent / "testlist01.txt"
    if test_path.is_dir():
        test_path = test_path / "testlist01.txt"

    return train_path, test_path


def create_dataloaders(split: str, val_ratio: float = 0.15, seed: int = 42):
    video_root = _resolve_data_root()
    video_index = _get_video_index()
    train_file, test_file = _resolve_split_files()
    subdirs = tuple(VIDEO_SUBDIRS) if VIDEO_SUBDIRS else ()

    common_loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": False,
    }
    if NUM_WORKERS > 0:
        common_loader_args["prefetch_factor"] = 2

    if split in ("train", "val"):
        full_train = UCF101DecordDataset(
            split_file=train_file,
            class_ind_file=CLASS_IND,
            video_root=video_root,
            subdirs=subdirs,
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=True,
            video_index=video_index,
        )
        train_samples, val_samples = split_samples_by_group(
            full_train.samples, val_ratio=val_ratio, seed=seed
        )
        is_train = split == "train"
        dataset = UCF101DecordDataset(
            split_file=train_file,
            class_ind_file=CLASS_IND,
            video_root=video_root,
            subdirs=subdirs,
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=is_train,
            samples=train_samples if is_train else val_samples,
            video_index=video_index,
        )
        loader = DataLoader(dataset, shuffle=is_train, **common_loader_args)
    elif split == "test":
        dataset = UCF101DecordDataset(
            split_file=test_file,
            class_ind_file=CLASS_IND,
            video_root=video_root,
            subdirs=subdirs,
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=False,
            video_index=video_index,
        )
        loader = DataLoader(dataset, shuffle=False, **common_loader_args)
    else:
        raise ValueError(f"Unknown split: {split}")

    return dataset, loader