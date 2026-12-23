from src.dataset.run_dataset import dataset_report
from src.evaluation.evaluate_pretrained import evaluate_model, evaluate_model_multiclip, UCF101MultiClipDecordDataset
from src.utils.paths import WEIGHTS_ROOT
from torch import nn
import json
import numpy as np
import torch
from pathlib import Path
from src.dataset.dataloaders import create_dataloaders
from src.utils.paths import COMPARISON_RESULT_ROOT, WEIGHTS_ROOT, PROJECT_ROOT
from src.train_feedback.load_weights import load_feedback_checkpoint, create_model
from src.train_feedback.train import train_model
from torch.utils.data import DataLoader
from src.utils.paths import (
    CLASS_IND,
    DATA_ROOT,
    SPLIT_ROOT,
    TEST_SPLIT_FILE,
    TRAIN_SPLIT_FILE,
    VIDEO_SUBDIRS,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 101
weights_dir = Path("/kaggle/input/datasets/hamidmehranfar01/lorafb-feedback-weights/feedback_weights/weights")
MODELS_TO_COMPARE = {
    "full_feedback": {
        "path": weights_dir / "full.pth",
        "feedback_connection": [(4, 3), (4, 2), (4, 1), (3, 2), (3, 1), (2, 1)],
        "is_baseline": False,
    },
    "baseline": {
        "path": WEIGHTS_ROOT,
        "feedback_connection": None,
        "is_baseline": True,
    },
    "one_level_feedback": {
        "path": weights_dir / "one_level.pth",
        "feedback_connection": [(4, 3), (3, 2), (2, 1)],
        "is_baseline": False,
    },
    "four_to_one_feedback": {
        "path": weights_dir / "4_1_feedback.pth",
        "feedback_connection": [(4, 1)],
        "is_baseline": False,
    },
}

def main():
    # test_dataset, test_loader = create_dataloaders("test")
    # class_names = getattr(test_dataset, "classes", None)
    # criterion = nn.CrossEntropyLoss()
    # base_dir = Path(COMPARISON_RESULT_ROOT)

    # results = {}
    # npz_paths = {}

    # for name, cfg in MODELS_TO_COMPARE.items():
    #     if cfg["is_baseline"]:
    #         model = create_model(cfg["path"], num_classes=NUM_CLASSES, device=DEVICE)
    #     else:
    #         model = load_feedback_checkpoint(
    #             checkpoint_path=cfg["path"],
    #             feedback_connection=cfg["feedback_connection"],
    #             num_classes=NUM_CLASSES,
    #             device=DEVICE,
    #             strict=True,
    #         )

    #     plot_dir = base_dir / name
    #     metrics = evaluate_model(
    #         model=model,
    #         test_loader=test_loader,
    #         criterion=criterion,
    #         device=DEVICE,
    #         num_classes=NUM_CLASSES,
    #         class_names=class_names,
    #         plot_dir=plot_dir,
    #         return_details=True,
    #     )
    #     results[name] = metrics
    #     npz_paths[name] = plot_dir / "evaluation_metrics.npz"

    #     del model
    #     if torch.cuda.is_available():
    #         torch.cuda.empty_cache()

    # base_top1 = results["baseline"]["top1_accuracy"]
    # base_npz = np.load(npz_paths["baseline"])

    # summary = {}
    # for name, metrics in results.items():
    #     entry = {
    #         **metrics,
    #         "delta_top1_vs_baseline": round(metrics["top1_accuracy"] - base_top1, 4),
    #     }
    #     if name != "baseline":
    #         cur = np.load(npz_paths[name])
    #         if np.array_equal(base_npz["labels"], cur["labels"]):
    #             b_ok = base_npz["correctness"].astype(bool)
    #             c_ok = cur["correctness"].astype(bool)
    #             entry["flipped_to_correct"] = int((~b_ok & c_ok).sum())
    #             entry["flipped_to_incorrect"] = int((b_ok & ~c_ok).sum())
    #     summary[name] = entry

    # summary_path = base_dir / "comparison_summary.json"
    # summary_path.write_text(json.dumps(summary, indent=2))
    # print(json.dumps(summary, indent=2))

    model = load_feedback_checkpoint(
        checkpoint_path=weights_dir / "full.pth",
        feedback_connection=[(4, 3), (4, 2), (4, 1), (3, 2), (3, 1), (2, 1)],
        num_classes=NUM_CLASSES,
        device=DEVICE,
        strict=True,
    )

    test_dataset = UCF101MultiClipDecordDataset(
        split_file=TEST_SPLIT_FILE,
        class_ind_file=CLASS_IND,
        video_root=DATA_ROOT,
        num_clips=5,           # Extract 5 uniformly spaced clips per video
        frames_per_clip=16,
        step_between_clips=16
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=8,          # Process 8 videos at a time (8 * 5 = 40 clips/batch)
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    # 2. Run Multi-Clip Evaluation
    top1_acc, top5_acc, test_loss = evaluate_model_multiclip(
        model=model,
        test_loader=test_loader,
        criterion=torch.nn.CrossEntropyLoss(),
        device=DEVICE,
        num_classes=101
    )


if __name__ == "__main__":
    main()

# model = create_model_with_feedback(WEIGHTS_ROOT, feedback_connection=[(4, 1)], num_classes=NUM_CLASSES, device=DEVICE)
# dataset_report()
# model = create_model(WEIGHTS_ROOT, num_classes=NUM_CLASSES, device=DEVICE)
# test_dataset, test_video_loader = create_dataloaders("test")
# criterion = nn.CrossEntropyLoss()
# accuracy = evaluate_model(model, test_video_loader, criterion, DEVICE, NUM_CLASSES)

# train_dataset, train_video_loader = create_dataloaders("train")
# val_dataset, val_video_loader = create_dataloaders("val")
# history = train_model(
#     model, 
#     train_video_loader, 
#     val_video_loader, 
#     num_epochs=15, 
#     device=DEVICE
# )


