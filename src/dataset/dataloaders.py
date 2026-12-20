from pathlib import Path
from torch.utils.data import DataLoader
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
from src.dataset.decord_dataset import (
    UCF101DecordDataset,
    build_combined_video_index,
    split_samples_by_group,
)

_CACHED_VIDEO_INDEX = None


def _get_video_index():
    global _CACHED_VIDEO_INDEX
    if _CACHED_VIDEO_INDEX is None:
        subdirs = VIDEO_SUBDIRS if "VIDEO_SUBDIRS" in globals() else ("train", "val", "test")
        _CACHED_VIDEO_INDEX = build_combined_video_index(Path(DATA_ROOT), subdirs)
    return _CACHED_VIDEO_INDEX


def create_dataloaders(split: str, val_ratio: float = 0.15, seed: int = 42):
    subdirs = VIDEO_SUBDIRS if "VIDEO_SUBDIRS" in globals() else ("train", "val", "test")
    video_index = _get_video_index()

    train_file = Path(TRAIN_SPLIT_FILE if "TRAIN_SPLIT_FILE" in globals() else SPLIT_ROOT)
    test_file = Path(
        TEST_SPLIT_FILE
        if "TEST_SPLIT_FILE" in globals()
        else Path(train_file).parent / "testlist01.txt"
    )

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
            video_root=DATA_ROOT,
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
            video_root=DATA_ROOT,
            subdirs=subdirs,
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=is_train,
            samples=train_samples if is_train else val_samples,
        )
        loader = DataLoader(dataset, shuffle=is_train, **common_loader_args)
    elif split == "test":
        dataset = UCF101DecordDataset(
            split_file=test_file,
            class_ind_file=CLASS_IND,
            video_root=DATA_ROOT,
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