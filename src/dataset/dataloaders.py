from torch.utils.data import DataLoader
from src.utils.dataset_configs import FRAMES_PER_CLIP, STEP_BETWEEN_CLIPS, BATCH_SIZE, NUM_WORKERS
from src.utils.paths import DATA_ROOT
from src.dataset.jpg_dataset import UCF101JpgClips


def create_dataloaders(split):
    common_loader_args = {
        "batch_size": BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
        "persistent_workers": NUM_WORKERS > 0,
    }
    if NUM_WORKERS > 0:
        common_loader_args["prefetch_factor"] = 2

    if split == "train":
        dataset = UCF101JpgClips(
            jpg_root=str(DATA_ROOT / "train"),
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=True,
        )
        loader = DataLoader(dataset, shuffle=True, **common_loader_args)
    elif split in ("val", "test"):
        dataset = UCF101JpgClips(
            jpg_root=str(DATA_ROOT / split),
            frames_per_clip=FRAMES_PER_CLIP,
            step_between_clips=STEP_BETWEEN_CLIPS,
            train=False,
        )
        loader = DataLoader(dataset, shuffle=False, **common_loader_args)
    else:
        raise ValueError(f"Unknown split: {split}")

    return dataset, loader