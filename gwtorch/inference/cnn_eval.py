import argparse
import os
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Dataset

from gwtorch.modules.general_utils import (
    compute_roc_auc_with_misclassifications,
    plot_confusion_matrix,
    plot_roc_curves,
    print_misclassified_files,
    save_misclassified_files_to_txt,
)
from gwtorch.modules.ml_utils import (
    build_default_transform,
    get_model,
    get_safe_dataloader_workers,
    resolve_eval_files,
    seed_everything,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CNN / SimpleCNN for GW classification")
    parser.add_argument(
        "--model",
        type=str,
        default="CNN",
        choices=["CNN", "SimpleCNN"],
        help="CNN architecture matching the checkpoint (auto-detected if mismatched).",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--model-path",
        type=str,
        default="cnn_model.pth",
        help="Model filename inside ./models or direct path to a .pth checkpoint.",
    )
    parser.add_argument(
        "--path-name",
        type=str,
        default="data",
        help='Path to the dataset directory. Default is "data".',
    )
    parser.add_argument(
        "--results-dir",
        type=str,
        default="inference_results",
        help="Directory to save inference outputs.",
    )
    parser.add_argument(
        "--num-classes",
        type=int,
        choices=[2, 3],
        default=3,
        help="Number of output classes in the checkpoint.",
    )
    parser.add_argument(
        "--eval-split",
        type=str,
        choices=["auto", "test", "val", "all"],
        default="auto",
        help=(
            "Which subset of --path-name to evaluate: 'auto' (default) uses the held-out "
            "test split when --path-name is the training dataset and all files when --path-name "
            "is a standalone test directory."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for deterministic split reproduction.")
    return parser.parse_args()


class GWDataset(Dataset):
    def __init__(self, file_list, transform=None, num_classes=3):
        self.file_list = file_list
        self.transform = transform
        self.label_map = (
            {"lensed": 0, "eccentric": 1}
            if num_classes == 2
            else {"lensed": 0, "eccentric": 1, "unlensed": 2}
        )

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]

        arr = np.load(file_path)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]

        arr = torch.from_numpy(arr.astype(np.float32))
        if self.transform:
            arr = self.transform(arr)

        label_str = Path(file_path).parent.name.lower()
        label = self.label_map[label_str]

        return arr, label, file_path


def custom_collate_fn(batch):
    if len(batch[0]) == 2:
        images, labels = zip(*batch)
        img_paths = [None] * len(batch)
        weights = None
    elif len(batch[0]) == 3:
        images, labels, img_paths = zip(*batch)
        weights = None
    elif len(batch[0]) == 4:
        images, labels, weights, img_paths = zip(*batch)
    else:
        raise ValueError(f"Unexpected sample format: {len(batch[0])} elements")

    return torch.stack(images), torch.tensor(labels), weights, img_paths


def resolve_checkpoint_path(model_path_arg):
    candidate = Path(model_path_arg)
    if candidate.exists():
        return candidate
    in_models = Path("./models") / model_path_arg
    if in_models.exists():
        return in_models
    raise FileNotFoundError(
        f"No pre-trained model found at '{model_path_arg}' or '{in_models}'."
    )


def infer_cnn_arch_and_classes(state_dict, requested_model, requested_classes):
    inferred_model = "CNN" if "conv3.weight" in state_dict else "SimpleCNN"
    if inferred_model != requested_model:
        print(
            f"Note: Checkpoint architecture is '{inferred_model}' (overriding --model {requested_model})."
        )
    inferred_classes = requested_classes
    if "fc2.bias" in state_dict:
        ckpt_classes = int(state_dict["fc2.bias"].shape[0])
        if ckpt_classes in (2, 3) and ckpt_classes != requested_classes:
            print(
                f"Note: Checkpoint has {ckpt_classes} output classes (overriding --num-classes {requested_classes})."
            )
            inferred_classes = ckpt_classes
    return inferred_model, inferred_classes


def load_eval_data(path_name, batch_size, num_classes, eval_split, model_path, seed):
    eval_files = resolve_eval_files(
        path_name=path_name,
        num_classes=num_classes,
        eval_split=eval_split,
        model_path=model_path,
        seed=seed,
    )
    transform = build_default_transform()
    test_data = GWDataset(eval_files, transform=transform, num_classes=num_classes)
    num_channels = test_data[0][0].shape[0] if isinstance(test_data[0][0], torch.Tensor) else 3

    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=get_safe_dataloader_workers(),
        collate_fn=custom_collate_fn,
    )
    return num_channels, test_loader


def evaluate_and_plot(model, test_loader, device, results_dir, class_names, result_model_name):
    out_dir = Path(results_dir) / f"{result_model_name}_results"
    (out_dir / "Plots").mkdir(parents=True, exist_ok=True)

    test_fpr, test_tpr, test_roc_auc, test_labels, test_preds, _, test_misclassified = (
        compute_roc_auc_with_misclassifications(model, test_loader, device, class_names)
    )

    print_misclassified_files(test_misclassified, "Test Set")
    save_misclassified_files_to_txt(test_misclassified, "Test", out_dir / "misclassified_test.txt")

    plot_roc_curves(test_fpr, test_tpr, test_roc_auc, class_names, " (Test Set)", out_dir)
    plot_confusion_matrix(test_labels, test_preds, class_names, " (Test Set)", out_dir)

    print("\nTest Classification Report:")
    test_report = classification_report(
        test_labels, test_preds, target_names=class_names, zero_division=0
    )
    print(test_report)
    with open(out_dir / "test_classification_report.txt", "w") as f:
        f.write("Test Classification Report:\n")
        f.write(test_report)

    return test_misclassified


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    ckpt_file = resolve_checkpoint_path(args.model_path)
    state_dict = torch.load(ckpt_file, map_location=device)
    arch_name, num_classes = infer_cnn_arch_and_classes(
        state_dict, args.model, args.num_classes
    )

    num_channels, test_loader = load_eval_data(
        path_name=args.path_name,
        batch_size=args.batch_size,
        num_classes=num_classes,
        eval_split=args.eval_split,
        model_path=ckpt_file,
        seed=args.seed,
    )

    model = get_model(
        name=arch_name,
        num_channels=num_channels,
        device=device,
        num_classes=num_classes,
    )
    model.load_state_dict(state_dict)
    print(f"Model ({arch_name}, {num_classes} classes) loaded from {ckpt_file}")

    class_names = (
        ["Lensed", "Eccentric"]
        if num_classes == 2
        else ["Lensed", "Eccentric", "Quasi-Circular Unlensed"]
    )
    result_model_name = f"Binary_{arch_name}" if num_classes == 2 else arch_name

    test_misclassified = evaluate_and_plot(
        model,
        test_loader,
        device,
        args.results_dir,
        class_names,
        result_model_name=result_model_name,
    )

    print("\nInference complete. Summary:")
    print(f"Test misclassifications: {len(test_misclassified)}")


if __name__ == "__main__":
    main()
