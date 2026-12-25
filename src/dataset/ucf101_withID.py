import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from pathlib import Path
from src.utils.paths import (
    DATA_ROOT,
    TEST_SPLIT_FILE,
)
from src.utils.dataset_configs import (
    BATCH_SIZE,
    FRAMES_PER_CLIP,
    NUM_WORKERS,
    STEP_BETWEEN_CLIPS,
)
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
    annotation_path=TEST_SPLIT_FILE,
    frames_per_clip=FRAMES_PER_CLIP,
    step_between_clips=STEP_BETWEEN_CLIPS,
    batch_size=BATCH_SIZE,
    num_workers=NUM_WORKERS
):
    annotation_path = Path(annotation_path)
    if annotation_path.is_file():
        annotation_path = annotation_path.parent
    test_transform = transforms.Compose([
        transforms.Lambda(lambda v: v.permute(0, 3, 1, 2)),
        transforms.ConvertImageDtype(torch.float32),
        transforms.Resize((256, 340), antialias=True),
        transforms.CenterCrop((256, 256)),
        transforms.Resize((224, 224), antialias=True),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    test_set = UCF101WithVideoID(
        root=data_root,
        annotation_path=annotation_path,
        frames_per_clip=frames_per_clip,
        step_between_clips=step_between_clips,
        fold=1,
        train=False,
        transform=test_transform,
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