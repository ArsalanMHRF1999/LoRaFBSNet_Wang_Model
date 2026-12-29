
from dataset.ucf101_withID import create_test_loaders
import torch
from torch import nn
from pathlib import Path
import numpy as np
from src.utils.model_configs import DEVICE, NUM_CLASSES
from src.utils.paths import WEIGHTS_ROOT, COMPARISON_RESULT_ROOT
from src.evaluation.evaluate_pretrained import evaluate_model
from src.train_feedback.load_weights import load_feedback_checkpoint, create_model
import json


MODELS_TO_COMPARE = {
    # "full_feedback": {
    #     "path": weights_dir / "full.pth",
    #     "feedback_connection": [(4, 3), (4, 2), (4, 1), (3, 2), (3, 1), (2, 1)],
    #     "is_baseline": False,
    # },
    "baseline": {
        "path": WEIGHTS_ROOT,
        "feedback_connection": None,
        "is_baseline": True,
    },
    # "one_level_feedback": {
    #     "path": weights_dir / "one_level.pth",
    #     "feedback_connection": [(4, 3), (3, 2), (2, 1)],
    #     "is_baseline": False,
    # },
    # "four_to_one_feedback": {
    #     "path": weights_dir / "4_1_feedback.pth",
    #     "feedback_connection": [(4, 1)],
    #     "is_baseline": False,
    # },
}

def model_evaluation(models = MODELS_TO_COMPARE):
    train_dataset, train_loader = create_test_loaders(train=True)
    class_names = getattr(train_dataset, "classes", None)
    criterion = nn.CrossEntropyLoss()
    base_dir = Path(COMPARISON_RESULT_ROOT)

    results = {}
    npz_paths = {}

    for name, cfg in models.items():
        if cfg["is_baseline"]:
            model = create_model(cfg["path"], num_classes=NUM_CLASSES, device=DEVICE)
        else:
            model = load_feedback_checkpoint(
                checkpoint_path=cfg["path"],
                feedback_connection=cfg["feedback_connection"],
                num_classes=NUM_CLASSES,
                device=DEVICE,
                strict=True,
            )

        plot_dir = base_dir / name
        metrics = evaluate_model(
            model=model,
            test_loader=train_loader,
            criterion=criterion,
            device=DEVICE,
            num_classes=NUM_CLASSES,
            class_names=class_names,
            plot_dir=plot_dir,
            return_details=True,
        )
        skipped_path = plot_dir / "skipped_clips.json"
        skipped_path.write_text(
            json.dumps(
                [
                    {"idx": i, "error_type": et, "message": msg}
                    for i, et, msg in train_dataset.skipped_indices
                ],
                indent=2,
            ),
            encoding="utf-8",
        )
        metrics["skipped_clips_count"] = len(train_dataset.skipped_indices)
        results[name] = metrics
        npz_paths[name] = plot_dir / "evaluation_metrics.npz"

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    base_top1 = results["baseline"]["top1_accuracy"]
    base_npz = np.load(npz_paths["baseline"])

    summary = {}
    for name, metrics in results.items():
        entry = {
            **metrics,
            "delta_top1_vs_baseline": round(metrics["top1_accuracy"] - base_top1, 4),
        }
        if name != "baseline":
            cur = np.load(npz_paths[name])
            if np.array_equal(base_npz["labels"], cur["labels"]):
                b_ok = base_npz["correctness"].astype(bool)
                c_ok = cur["correctness"].astype(bool)
                entry["flipped_to_correct"] = int((~b_ok & c_ok).sum())
                entry["flipped_to_incorrect"] = int((b_ok & ~c_ok).sum())
        summary[name] = entry

    summary_path = base_dir / "comparison_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))