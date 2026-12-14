from pathlib import Path
from torch.utils.data import DataLoader
from src.utils.dataset_configs import FRAMES_PER_CLIP, STEP_BETWEEN_CLIPS, BATCH_SIZE, NUM_WORKERS
from src.utils.paths import DATA_ROOT
from src.dataset.decord_dataset import DecordUCF101Dataset  # assuming you save DecordUCF101Dataset here


def create_dataloaders(split):
    split_dir = Path(DATA_ROOT) / split
    if not split_dir.exists():
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    common_loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": False,  # keeps worker RAM bounded on Kaggle
    }
    if NUM_WORKERS > 0:
        common_loader_args["prefetch_factor"] = 2

    if split == "train":
        dataset = DecordUCF101Dataset(
            split_dir=split_dir,
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=True,
        )
        loader = DataLoader(dataset, shuffle=True, **common_loader_args)
    elif split in ("val", "test"):
        dataset = DecordUCF101Dataset(
            split_dir=split_dir,
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=False,
        )
        loader = DataLoader(dataset, shuffle=False, **common_loader_args)
    else:
        raise ValueError(f"Unknown split: {split}")

    return dataset, loader