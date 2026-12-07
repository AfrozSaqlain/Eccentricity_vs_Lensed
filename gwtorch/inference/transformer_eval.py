import argparse
import os
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
from sklearn.preprocessing import LabelBinarizer
from torch.utils.data import DataLoader, Dataset

from gwtorch.modules.general_utils import (
    get_file_prefix,
    plot_roc_curves,
    # print_misclassified_files,
    save_misclassified_files_to_txt,
)
from gwtorch.modules.ml_utils import (
    build_default_transform,
    get_model,
    get_safe_dataloader_workers,
    resolve_eval_files,
    resolve_meta_csv_path,
    seed_everything,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Transformer for GW classification")
    parser.add_argument("--model", type=str, default="ViT", choices=["CvT", "ViT", "ViTLinear"], help="Model to evaluate")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--model-path", type=str, default="vit_model.pth", help="Path to the trained model (.pth file)")
    parser.add_argument("--path-name", type=str, default="data", help="Path to the dataset directory.")
    parser.add_argument("--results-dir", type=str, default="inference_results", help="Path to save inference results.")
    parser.add_argument("--meta-csv", type=str, default=None, help="Optional path to the metadata CSV file.")
    parser.add_argument("--lnB-min", type=float, default=None, help="Minimum lnB value for confusion matrix filtering.")
    parser.add_argument("--lnB-max", type=float, default=None, help="Maximum lnB value for confusion matrix filtering.")
    parser.add_argument("--num-classes", type=int, choices=[2, 3], default=3, help="Number of output classes in the checkpoint.")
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
    def __init__(self, file_list, transform=None, path_name="data", meta_csv=None, num_classes=3):
        self.file_list = file_list
        self.transform = transform
        self.label_map = (
            {"lensed": 0, "eccentric": 1}
            if num_classes == 2
            else {"lensed": 0, "eccentric": 1, "unlensed": 2}
        )

        csv_path = resolve_meta_csv_path(path_name=path_name, meta_csv=meta_csv)
        if csv_path.exists():
            self.df = pd.read_csv(csv_path)
            if "sample" in self.df.columns:
                self.df = self.df.set_index("sample")
        else:
            print(f"Warning: Metadata file not found at {csv_path}. lnB values will default to 0.")
            self.df = None

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = self.file_list[idx]

        arr = np.load(file_path).astype(np.float32)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        arr = torch.from_numpy(arr)

        if self.transform:
            arr = self.transform(arr)

        label_str = Path(file_path).parent.name.lower()
        label = self.label_map[label_str]

        ln_B = 0.0
        if self.df is not None:
            stem = Path(file_path).stem.split("-")[0]
            if stem.isdigit():
                file_number = int(stem)
                if file_number in self.df.index:
                    if label_str == "lensed" and "lens_lnB" in self.df.columns:
                        ln_B = float(self.df.loc[file_number, "lens_lnB"])
                    elif label_str == "eccentric" and "ecc_lnB" in self.df.columns:
                        ln_B = float(self.df.loc[file_number, "ecc_lnB"])
                    elif label_str == "unlensed":
                        ln_B = 100.0

        return arr, label, ln_B, file_path


def custom_collate_fn(batch):
    images, labels, lnBs, img_paths = zip(*batch)
    return torch.stack(images), torch.tensor(labels), lnBs, img_paths


def resolve_checkpoint_path(model_path_arg):
    candidate = Path(model_path_arg)
    if candidate.exists():
        return candidate
    in_models = Path("./models") / model_path_arg
    if in_models.exists():
        return in_models
    raise FileNotFoundError(
        f"No model found at '{model_path_arg}' or '{in_models}'. Please provide a valid model path."
    )


def load_eval_data(path_name, batch_size, meta_csv, num_classes, eval_split, model_path, seed):
    eval_files = resolve_eval_files(
        path_name=path_name,
        num_classes=num_classes,
        eval_split=eval_split,
        model_path=model_path,
        seed=seed,
    )
    transform = build_default_transform()
    test_data = GWDataset(
        eval_files,
        transform=transform,
        path_name=path_name,
        meta_csv=meta_csv,
        num_classes=num_classes,
    )
    num_channels = test_data[0][0].shape[0]
    test_loader = DataLoader(
        test_data,
        batch_size=batch_size,
        shuffle=False,
        num_workers=get_safe_dataloader_workers(),
        collate_fn=custom_collate_fn,
    )
    return num_channels, test_loader


def compute_roc_auc_with_misclassifications(model, data_loader, device, class_names):
    model.eval()
    all_labels, all_predictions, all_probabilities, all_img_paths, all_lnBs = [], [], [], [], []

    with torch.no_grad():
        for data, labels, lnBs, img_paths in data_loader:
            data, labels = data.to(device), labels.to(device)

            outputs = model(data)
            probabilities = F.softmax(outputs, dim=1)
            predictions = torch.argmax(outputs, dim=1)

            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predictions.cpu().numpy())
            all_probabilities.extend(probabilities.cpu().numpy())
            all_img_paths.extend(img_paths)
            all_lnBs.extend(lnBs)

    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probabilities = np.array(all_probabilities)
    all_lnBs = np.array(all_lnBs)

    misclassified_mask = all_labels != all_predictions
    misclassified_indices = np.where(misclassified_mask)[0]
    misclassified_info = [
        {
            "file_path": all_img_paths[idx],
            "true_label": all_labels[idx],
            "predicted_label": all_predictions[idx],
            "true_class": class_names[all_labels[idx]],
            "predicted_class": class_names[all_predictions[idx]],
            "prediction_probabilities": all_probabilities[idx],
        }
        for idx in misclassified_indices
    ]

    label_binarizer = LabelBinarizer().fit(range(len(class_names)))
    y_true_binary = label_binarizer.transform(all_labels)
    if y_true_binary.shape[1] == 1:
        y_true_binary = np.hstack([1 - y_true_binary, y_true_binary])
    n_classes = y_true_binary.shape[1]

    fpr, tpr, roc_auc = {}, {}, {}
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_binary[:, i], all_probabilities[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    all_fpr = np.unique(np.concatenate([fpr[i] for i in range(n_classes)]))
    mean_tpr = sum(np.interp(all_fpr, fpr[i], tpr[i]) for i in range(n_classes)) / n_classes
    fpr["macro"], tpr["macro"] = all_fpr, mean_tpr
    roc_auc["macro"] = auc(fpr["macro"], tpr["macro"])

    return fpr, tpr, roc_auc, all_labels, all_predictions, misclassified_info, all_lnBs


def plot_confusion_matrix(y_true, y_pred, class_names, title_suffix="", results_dir=None):
    if len(y_true) == 0:
        print(f"Skipping confusion matrix for '{title_suffix}': No data points after filtering.")
        return

    prefix = get_file_prefix(results_dir) if results_dir else ""
    title = title_suffix.replace(" ", "_").replace("(", "").replace(")", "").replace(",", "")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    row_sums = cm.sum(axis=1)[:, np.newaxis]
    cm_percentage = np.divide(
        cm.astype("float") * 100,
        row_sums,
        out=np.zeros_like(cm, dtype=float),
        where=row_sums != 0,
    )

    pct_sym = "\\%" if mpl.rcParams.get("text.usetex") else "%"
    annotations = [
        [f"{cm_percentage[i, j]:.1f}{pct_sym}" for j in range(cm.shape[1])]
        for i in range(cm.shape[0])
    ]

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm_percentage,
        annot=annotations,
        fmt="",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    ax.set_title(rf"Confusion Matrix{title_suffix}")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()

    if results_dir:
        results_dir = Path(results_dir)
        os.makedirs(results_dir / "Plots", exist_ok=True)
        fig.savefig(results_dir / f"Plots/{prefix}_Confusion_Matrix{title}.pdf", dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_and_plot(model, test_loader, device, results_dir, result_model_name, args, class_names):
    out_dir = Path(results_dir) / f"{result_model_name}_results"
    (out_dir / "Plots").mkdir(parents=True, exist_ok=True)

    test_fpr, test_tpr, test_roc_auc, test_labels, test_preds, test_misclassified, test_lnBs = (
        compute_roc_auc_with_misclassifications(model, test_loader, device, class_names)
    )

    # print_misclassified_files(test_misclassified, "Test Set")
    save_misclassified_files_to_txt(test_misclassified, "Test", out_dir / "misclassified_test.txt")

    plot_roc_curves(test_fpr, test_tpr, test_roc_auc, class_names, " (Test Set)", out_dir)
    plot_confusion_matrix(test_labels, test_preds, class_names, " (Test Set, All Data)", out_dir)

    if args.lnB_min is not None or args.lnB_max is not None:
        mask = np.ones_like(test_lnBs, dtype=bool)
        filter_parts = []

        if args.lnB_min is not None:
            mask &= test_lnBs >= args.lnB_min
            filter_parts.append(f"lnB >= {args.lnB_min}")

        if args.lnB_max is not None:
            mask &= test_lnBs <= args.lnB_max
            filter_parts.append(f"lnB <= {args.lnB_max}")

        filtered_labels = test_labels[mask]
        filtered_preds = test_preds[mask]

        filter_str = " and ".join(filter_parts)
        title_suffix = f" (Test Set, Filtered by {filter_str})"

        print("-" * 50)
        print(f"Plotting filtered confusion matrix for: {filter_str}")
        print(f"{len(filtered_labels)} out of {len(test_labels)} samples remaining.")
        print("-" * 50)

        plot_confusion_matrix(filtered_labels, filtered_preds, class_names, title_suffix, out_dir)

    print("\nTest Classification Report (on evaluated test data):")
    report = classification_report(
        test_labels,
        test_preds,
        labels=list(range(len(class_names))),
        target_names=class_names,
        zero_division=0,
    )
    print(report)
    with open(out_dir / "test_classification_report.txt", "w") as f:
        f.write("Test Classification Report:\n" + report)


def main():
    args = parse_args()
    seed_everything(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    ckpt_file = resolve_checkpoint_path(args.model_path)
    state_dict = torch.load(ckpt_file, map_location=device)

    num_channels, test_loader = load_eval_data(
        path_name=args.path_name,
        batch_size=args.batch_size,
        meta_csv=args.meta_csv,
        num_classes=args.num_classes,
        eval_split=args.eval_split,
        model_path=ckpt_file,
        seed=args.seed,
    )
    model = get_model(args.model, num_channels=num_channels, device=device, num_classes=args.num_classes)
    model.load_state_dict(state_dict)
    print(f"Model loaded from {ckpt_file}")

    class_names = (
        ["Lensed", "Eccentric"]
        if args.num_classes == 2
        else ["Lensed", "Eccentric", "Quasi-Circular Unlensed"]
    )
    result_model_name = f"Binary_{args.model}" if args.num_classes == 2 else args.model
    evaluate_and_plot(model, test_loader, device, args.results_dir, result_model_name, args, class_names)


if __name__ == "__main__":
    main()
