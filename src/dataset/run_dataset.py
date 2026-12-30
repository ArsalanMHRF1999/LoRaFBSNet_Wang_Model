from src.dataset.dataloaders import create_dataloaders
from src.utils.paths import DATA_ROOT, TEST_SPLIT_FILE, TRAIN_SPLIT_FILE
from src.utils.visualize_dataset import show_ucf_clip_sample_with_class
from src.dataset.groups_check import (
    make_group_contact_sheet, 
    audit_labels, audit_eval_parity,
    eval_by_group,
    eval_collapse_classes_by_group
)
from src.dataset.dataset_solutions import (
    evaluate_model,
    audit_fold,
    run_ablation_finetune
)
from src.train_feedback.load_weights import create_model
from src.utils.model_configs import DEVICE, NUM_CLASSES
from src.utils.paths import WEIGHTS_ROOT
from PIL import Image
from IPython.display import display
from collections import Counter
from pathlib import Path
import csv
import numpy as np

def dataset_report():
    model = create_model(WEIGHTS_ROOT, num_classes=NUM_CLASSES, device=DEVICE)
    train_dataset, train_video_loader = create_dataloaders("train")
    val_dataset, val_video_loader = create_dataloaders("val")
    test_dataset, test_video_loader = create_dataloaders("test")
    idx_to_class = train_dataset.idx_to_class
    all_class_indices = sorted(idx_to_class.keys())

    train_counts = Counter(label for _, label in train_dataset.samples)
    val_counts = Counter(label for _, label in val_dataset.samples)
    test_counts = Counter(label for _, label in test_dataset.samples)

    print(f"{'Idx':>3}  {'Class':<30} {'Train':>6} {'Val':>6} {'Test':>6} {'Total':>6}")
    print("-" * 65)

    for idx in all_class_indices:
        cls_name = idx_to_class[idx]
        tr = train_counts[idx]
        va = val_counts[idx]
        te = test_counts[idx]
        print(f"{idx:>3}  {cls_name:<30} {tr:>6} {va:>6} {te:>6} {tr + va + te:>6}")

    print("-" * 65)
    tot_tr = sum(train_counts.values())
    tot_va = sum(val_counts.values())
    tot_te = sum(test_counts.values())
    print(f"{'TOTAL':<35} {tot_tr:>6} {tot_va:>6} {tot_te:>6} {tot_tr + tot_va + tot_te:>6}")

    out_csv = Path("/kaggle/working/ucf101_class_counts.csv")
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class_idx", "class_name", "train", "val", "test", "total"])
        for idx in all_class_indices:
            tr, va, te = train_counts[idx], val_counts[idx], test_counts[idx]
            writer.writerow([idx, idx_to_class[idx], tr, va, te, tr + va + te])
    print(f"\nSaved CSV -> {out_csv}")
    missing_in_val = [idx_to_class[i] for i in all_class_indices if val_counts[i] == 0]
    missing_in_test = [idx_to_class[i] for i in all_class_indices if test_counts[i] == 0]
    print("Classes with 0 val videos :", len(missing_in_val), missing_in_val[:10])
    print("Classes with 0 test videos:", len(missing_in_test), missing_in_test[:10])

    # out_img = Path("/kaggle/working/group_sheet_Basketball.png")
    # make_group_contact_sheet(
    #     ucf_root=DATA_ROOT,
    #     class_name="Basketball",
    #     train_list_file=TRAIN_SPLIT_FILE,
    #     test_list_file=TEST_SPLIT_FILE,
    #     out_path=out_img,
    # )
    # display(Image.open(out_img))

    # Test visualization on any sample index
    show_ucf_clip_sample_with_class(
        test_video_loader.dataset,
        idx_to_class,
        sample_idx=10,
        n_show=8,
        title_prefix="Test UCF101 clip"
    )

    # audit_labels(
    #     train_dataset=train_dataset,
    #     test_dataset=test_dataset,
    #     class_ind_file=Path(DATA_ROOT) / "classInd.txt",
    #     val_dataset=val_dataset
    # )

    # audit_eval_parity(
    #     model = model,
    #     train_loader=train_video_loader,
    #     test_loader=test_video_loader,
    #     device=DEVICE
    # )

    # eval_by_group(
    #     model = model,
    #     test_loader=test_video_loader,
    #     device=DEVICE,
    #     num_classes=NUM_CLASSES,
    #     class_names=getattr(test_dataset, "classes", None)
    # )

    # eval_collapse_classes_by_group(
    #     model = model,
    #     test_loader=test_video_loader,
    #     device=DEVICE,
    #     num_classes=NUM_CLASSES,
    #     class_names=getattr(test_dataset, "classes", None)
    # )

    # train_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    # ds = getattr(train_video_loader, "dataset", None)
    # if hasattr(ds, "samples"):
    #     for s in ds.samples:
    #         lbl = s[1] if isinstance(s, (tuple, list)) else s["label"]
    #         train_counts[int(lbl)] += 1
    # elif hasattr(ds, "targets"):
    #     vals, cnts = np.unique(ds.targets, return_counts=True)
    #     train_counts[vals.astype(int)] = cnts
    # else:
    #     for batch in train_video_loader:
    #         lbls = batch["label"] if isinstance(batch, dict) else batch[1]
    #         vals, cnts = np.unique(lbls.cpu().numpy(), return_counts=True)
    #         train_counts[vals.astype(int)] += cnts
    # evaluate_model(
    #     model=model,
    #     test_loader=test_video_loader,
    #     device=DEVICE,
    #     num_classes=NUM_CLASSES,
    #     class_names=getattr(test_dataset, "classes", None),
    #     save_logits=True,
    #     train_counts=train_counts
    # )

    audit_fold(
        model=model,
        test_loader=test_video_loader,
        device=DEVICE,
        num_classes=NUM_CLASSES,
        fold_name="fold1",
    )

    # run_ablation_finetune(
    #     model=model,
    #     train_loader=train_video_loader,
    #     test_loader=test_video_loader,
    #     device=DEVICE,
    #     num_classes=NUM_CLASSES,
    #     epochs=5,
    #     label_smoothing=0.05,
    #     lr_backbone=2e-5,
    #     lr_head=3e-4,
    #     weight_decay=2e-4,
    # )



    
