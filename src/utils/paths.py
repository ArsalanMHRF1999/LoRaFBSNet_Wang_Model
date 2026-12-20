from pathlib import Path
import os

FEEDBACK_CONFIGS = {
    "Feedback 4-3": [(4, 3)],
    "Feedback 3-2": [(3, 2)],
}

# =====================================
# Project configuration
# =====================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIDEO_SUBDIRS = ("train", "val", "test")

# =====================================
# Environment detection
# =====================================

IS_KAGGLE = (
    os.environ.get("KAGGLE_KERNEL_RUN_TYPE") is not None
    or Path("/kaggle/input").exists()
)

# =====================================
# Storage configuration
# =====================================

if IS_KAGGLE:
    DATA_ROOT = Path(
        "/kaggle/input/datasets/matthewjansen/ucf101-action-recognition"
    )
    ANNOTATION_ROOT = Path("/kaggle/working/annotations")
    COMPARISON_RESULT_ROOT = Path("/kaggle/working/compare_results")
    OUTPUT_ROOT = Path("/kaggle/working/feedback_weights")
    JPG_ROOT = Path("/kaggle/working/ucf101_jpg")

    WEIGHTS_ROOT = Path(
        "/kaggle/input/models/mohammadmehranfar/lora-weights/"
        "pytorch/default/1/lorafb_snet18.pth"
    )
    FEEDBACK_CHECKPOINTS = {
        "Feedback 4-3": Path(
            "/kaggle/input/models/mohammadmehranfar/4-3-feedback/pytorch/default/1/best_feedback_model.pth"
        ),
        "Feedback 3-2": Path(
            "/kaggle/input/models/mohammadmehranfar/3-2-feedback/pytorch/default/1/best_feedback_model.pth"
        ),
    }

else:
    DATA_STORAGE = Path(r"D:\Arsalan_project")
    DATA_ROOT = DATA_STORAGE / "datasets" / "UCF101"
    ANNOTATION_ROOT = DATA_ROOT
    COMPARISON_RESULT_ROOT = DATA_STORAGE / "outputs" / "comparison_results"
    OUTPUT_ROOT = DATA_STORAGE / "outputs" / "feedback_weights"
    JPG_ROOT = DATA_STORAGE / "outputs" / "ucf101_jpg"

    WEIGHTS_ROOT = (
        DATA_STORAGE
        / "pretrained_weights"
        / "ucf101"
        / "lorafb_snet18.pth"
    )
    FEEDBACK_CHECKPOINTS = {
        "Feedback 4-3": DATA_STORAGE / "outputs" / "feedback_weights" / "weights" / "feedback_4_3" / "best_feedback_model.pth",
        "Feedback 3-2": DATA_STORAGE / "outputs" / "feedback_weights" / "weights" / "feedback_3_2" / "best_feedback_model.pth",
        "Feedback 3-1": DATA_STORAGE / "outputs" / "feedback_weights" / "weights" / "feedback_3_1" / "best_feedback_model.pth",
    }

# Split / label files (prefer ANNOTATION_ROOT if copied there, else repo ucfTrainTestlist)
def _resolve_annotation_file(filename: str) -> Path:
    kaggle_or_ann = ANNOTATION_ROOT / filename
    repo_file = PROJECT_ROOT / "ucfTrainTestlist" / filename
    return kaggle_or_ann if kaggle_or_ann.is_file() else repo_file

CLASS_IND = _resolve_annotation_file("classInd.txt")
TRAIN_SPLIT_FILE = _resolve_annotation_file("trainlist01.txt")
TEST_SPLIT_FILE = _resolve_annotation_file("testlist01.txt")
SPLIT_ROOT = TRAIN_SPLIT_FILE  # kept for backward compatibility

# =====================================
# Create output directories
# =====================================

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
COMPARISON_RESULT_ROOT.mkdir(parents=True, exist_ok=True)

# =====================================
# Configuration validation
# =====================================

print("=" * 50)
print(f"Running on Kaggle: {IS_KAGGLE}")
print(f"Project root: {PROJECT_ROOT}")
print(f"Dataset root: {DATA_ROOT}")
print(f"Video subdirs: {VIDEO_SUBDIRS}")
print(f"Annotation root: {ANNOTATION_ROOT}")
print(f"Class index: {CLASS_IND}")
print(f"Train split: {TRAIN_SPLIT_FILE}")
print(f"Test split: {TEST_SPLIT_FILE}")
print(f"Weights path: {WEIGHTS_ROOT}")
print(f"Output root: {OUTPUT_ROOT}")
print(f"Compare_Output root: {COMPARISON_RESULT_ROOT}")