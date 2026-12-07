import copy
import glob
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report
from sklearn.model_selection import KFold, train_test_split
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from gwtorch.modules.general_utils import (
    compute_roc_auc_with_misclassifications,
    plot_average_training_curves,
    plot_confusion_matrix,
    plot_kfold_roc_curves,
    plot_roc_curves,
    plot_training_curves,
    print_misclassified_files,
    save_misclassified_files_to_txt,
)
from gwtorch.modules.neural_net import (
    CNN_Model,
    SimpleCNN,
    create_cvt_model,
    create_vit_linear_model,
    create_vit_model,
)

###################################################################################################
# Constants for ML training and evaluation.
###################################################################################################

dropout = 0.2
class_names = ["Lensed", "Eccentric", "Quasi-Circular Unlensed"]
MULTI_CLASS_LABEL_MAP = {"lensed": 0, "eccentric": 1, "unlensed": 2}
BINARY_LABEL_MAP = {"lensed": 0, "eccentric": 1}

###################################################################################################


def get_safe_dataloader_workers(max_workers=8):
    """
    Determine a safe DataLoader worker count that respects Linux CPU affinity /
    HTCondor / Slurm slot allocations instead of spawning os.cpu_count() (= all host cores)
    workers per DataLoader.
    """
    env_limit = None
    for var in ("_CONDOR_NPROCS", "SLURM_CPUS_PER_TASK"):
        val = os.environ.get(var)
        if val and val.isdigit() and int(val) > 0:
            env_limit = int(val)
            break

    try:
        affinity_cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        affinity_cpus = os.cpu_count() or 1

    avail_cpus = min(affinity_cpus, env_limit) if env_limit is not None else affinity_cpus
    if avail_cpus <= 1:
        return 0
    return min(max_workers, max(1, avail_cpus - 1))


def build_default_transform():
    """Consistent 224x224 resize with antialiasing across training and inference."""
    return transforms.Compose([
        transforms.Resize((224, 224), antialias=True),
    ])


def resolve_meta_csv_path(path_name, meta_csv=None):
    """
    Resolve the `*_parameters.csv` metadata file reliably regardless of current
    working directory or whether `path_name` is relative or absolute.
    """
    data_dir = Path(path_name).expanduser().resolve()
    dataset_name = data_dir.name

    candidates = []
    if meta_csv:
        meta_str = str(meta_csv)
        if meta_str.endswith(".csv"):
            explicit = Path(meta_str).expanduser()
            candidates.append(explicit)
        else:
            candidates.append(data_dir.parent / "results" / f"{meta_str}_parameters.csv")
            candidates.append(Path("results") / f"{meta_str}_parameters.csv")

    candidates.append(data_dir.parent / "results" / f"{dataset_name}_parameters.csv")
    candidates.append(Path("results") / f"{dataset_name}_parameters.csv")

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def extract_sample_id(file_path):
    """
    Extract a hashable, sortable sample identifier from `<dir>/<class>/<id>.npy`
    so paired triplets (`eccentric/i.npy`, `lensed/i.npy`, `unlensed/i.npy`)
    always stay grouped in the same split.
    """
    stem = Path(file_path).stem.split("-")[0]
    if stem.isdigit():
        return (0, int(stem))
    return (1, stem)


def _relative_sample_key(file_path):
    p = Path(file_path)
    return f"{p.parent.name.lower()}/{p.name}"


def _collect_dataset_files(path_name, allowed_classes=None):
    all_files = glob.glob(os.path.join(str(path_name), "*", "*.npy"))
    if allowed_classes is not None:
        allowed_lower = {c.lower() for c in allowed_classes}
        all_files = [
            p for p in all_files if Path(p).parent.name.lower() in allowed_lower
        ]
    if not all_files:
        raise FileNotFoundError(
            f"No '.npy' files found under '{path_name}/*/'. "
            "Expected class subdirectories (e.g., lensed/eccentric/unlensed)."
        )
    all_files.sort(
        key=lambda p: (extract_sample_id(p), Path(p).parent.name.lower(), Path(p).name)
    )
    return all_files


def split_files_by_sample_id(all_files, seed=42):
    """
    Split dataset files into 70% train / 15% val / 15% test grouped by sample ID
    so paired triplets never leak across splits. Falls back to stratified file split
    only if there are fewer than 4 unique sample IDs.
    """
    grouped = defaultdict(list)
    for fpath in all_files:
        grouped[extract_sample_id(fpath)].append(fpath)

    unique_ids = sorted(grouped.keys())
    if len(unique_ids) < 4:
        labels = [Path(p).parent.name.lower() for p in all_files]
        train_files, temp_files, _, temp_labels = train_test_split(
            all_files, labels, test_size=0.3, stratify=labels, random_state=seed
        )
        val_files, test_files = train_test_split(
            temp_files, test_size=0.5, stratify=temp_labels, random_state=seed
        )
        return train_files, val_files, test_files

    train_ids, temp_ids = train_test_split(
        unique_ids, test_size=0.3, random_state=seed, shuffle=True
    )
    val_ids, test_ids = train_test_split(
        temp_ids, test_size=0.5, random_state=seed, shuffle=True
    )

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    train_files = [p for sid in unique_ids if sid in train_set for p in grouped[sid]]
    val_files = [p for sid in unique_ids if sid in val_set for p in grouped[sid]]
    test_files = [p for sid in unique_ids if sid in test_set for p in grouped[sid]]
    return train_files, val_files, test_files


def get_split_manifest_path(model_save_path):
    p = Path(model_save_path)
    return p.with_name(f"{p.stem}_split.json")


def save_split_manifest(model_save_path, path_name, seed, train_files, val_files, test_files, num_classes=3):
    """Save the exact grouped train/val/test split alongside the saved `.pth` checkpoint."""
    manifest_path = get_split_manifest_path(model_save_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset_dir": str(Path(path_name).expanduser().resolve()),
        "seed": int(seed),
        "num_classes": int(num_classes),
        "train_keys": [_relative_sample_key(p) for p in train_files],
        "val_keys": [_relative_sample_key(p) for p in val_files],
        "test_keys": [_relative_sample_key(p) for p in test_files],
    }
    with open(manifest_path, "w") as f:
        json.dump(payload, f, indent=2)
    return manifest_path


def resolve_eval_files(path_name, num_classes=3, eval_split="auto", model_path=None, seed=42):
    """
    Select evaluation files cleanly:
    - `eval_split='all'`: evaluate on 100% of files in `path_name`.
    - `eval_split='auto'` (default):
        * If `path_name` is a standalone test directory distinct from the training
          directory recorded in `<model>_split.json`, evaluate on 100% of `path_name`.
        * If `path_name` points to the training directory, evaluate strictly on the
          held-out 15% test split so training/validation samples never leak into metrics.
    - `eval_split='test'` or `'val'`: restrict to the held-out test or validation split.
    """
    allowed = {"lensed", "eccentric"} if num_classes == 2 else {"lensed", "eccentric", "unlensed"}
    all_files = _collect_dataset_files(path_name, allowed_classes=allowed)

    if eval_split == "all":
        print(f"[Eval Split: all] Evaluating on all {len(all_files)} files in '{path_name}'.")
        return all_files

    resolved_data_dir = str(Path(path_name).expanduser().resolve())
    manifest = None
    if model_path is not None:
        mpath = Path(model_path)
        if not mpath.exists():
            mpath = Path("./models") / mpath
        split_file = get_split_manifest_path(mpath)
        if split_file.exists():
            try:
                with open(split_file, "r") as f:
                    manifest = json.load(f)
            except Exception:
                manifest = None

    if eval_split == "auto":
        if manifest is not None:
            if manifest.get("dataset_dir") != resolved_data_dir:
                print(
                    f"[Eval Split: auto] Standalone dataset '{path_name}' detected "
                    f"(distinct from training dataset) -> evaluating on all {len(all_files)} files."
                )
                return all_files

            test_keys = set(manifest.get("test_keys", []))
            matched = [p for p in all_files if _relative_sample_key(p) in test_keys]
            if matched:
                print(
                    f"[Eval Split: auto] '{path_name}' matches training dataset -> evaluating strictly "
                    f"on held-out test split ({len(matched)} of {len(all_files)} files). "
                    "Pass '--eval-split all' to evaluate on the entire directory."
                )
                return matched

        dir_name_lower = Path(path_name).name.lower()
        if "test" in dir_name_lower or "eval" in dir_name_lower:
            print(
                f"[Eval Split: auto] Test directory '{path_name}' detected -> "
                f"evaluating on all {len(all_files)} files."
            )
            return all_files

        _, _, test_files = split_files_by_sample_id(all_files, seed=seed)
        print(
            f"[Eval Split: auto] No standalone test folder or manifest mismatch; reproducing "
            f"grouped test split (seed={seed}: {len(test_files)} of {len(all_files)} files). "
            "Pass '--eval-split all' to evaluate on the entire directory."
        )
        return test_files

    # Explicit 'test' or 'val'
    key_field = "test_keys" if eval_split == "test" else "val_keys"
    if manifest is not None and manifest.get("dataset_dir") == resolved_data_dir:
        target_keys = set(manifest.get(key_field, []))
        matched = [p for p in all_files if _relative_sample_key(p) in target_keys]
        if matched:
            print(
                f"[Eval Split: {eval_split}] Loaded {len(matched)} '{eval_split}' files from saved split manifest."
            )
            return matched

    _, val_files, test_files = split_files_by_sample_id(all_files, seed=seed)
    chosen = test_files if eval_split == "test" else val_files
    print(
        f"[Eval Split: {eval_split}] Computed grouped '{eval_split}' split "
        f"(seed={seed}: {len(chosen)} of {len(all_files)} files)."
    )
    return chosen


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_directories(model_name=None, binary=False):
    os.makedirs("./models", exist_ok=True)
    prefix = f"Binary_{model_name}" if binary else f"{model_name}"
    os.makedirs(f"./results/{prefix}_results/Plots", exist_ok=True)


class GWDataset(Dataset):
    def __init__(self, file_list, transform=None, meta_csv="data", path_name="data", label_map=None):
        self.file_list = file_list
        self.transform = transform
        self.label_map = label_map if label_map is not None else MULTI_CLASS_LABEL_MAP

        csv_path = resolve_meta_csv_path(path_name=path_name, meta_csv=meta_csv)
        if csv_path.exists():
            self.df = pd.read_csv(csv_path)
            if "sample" in self.df.columns:
                self.df = self.df.set_index("sample")
        else:
            print(
                f"Warning: Metadata CSV not found at '{csv_path}'. Proceeding with default sample weights."
            )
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

        weight = 1.0
        return arr, label, weight, file_path


def custom_collate_fn(batch):
    images, labels, weights, file_paths = zip(*batch)
    return (
        torch.stack(images),
        torch.tensor(labels),
        torch.tensor(weights, dtype=torch.float32),
        file_paths,
    )


def filenames_to_label_indices(file_list, label_map=None):
    lmap = label_map if label_map is not None else MULTI_CLASS_LABEL_MAP
    return [lmap[Path(p).parent.name.lower()] for p in file_list]


def load_all_data(path_name="data", seed=42, batch_size=32, num_classes=3, return_splits=False):
    allowed = {"lensed", "eccentric"} if num_classes == 2 else {"lensed", "eccentric", "unlensed"}
    label_map = BINARY_LABEL_MAP if num_classes == 2 else MULTI_CLASS_LABEL_MAP

    all_files = _collect_dataset_files(path_name, allowed_classes=allowed)
    train_files, val_files, test_files = split_files_by_sample_id(all_files, seed=seed)

    train_labels = filenames_to_label_indices(train_files, label_map=label_map)
    counts = Counter(train_labels)
    total = sum(counts.values())
    class_weights = torch.tensor(
        [total / counts[i] for i in range(num_classes)], dtype=torch.float32
    )

    transform = build_default_transform()
    meta_csv_name = Path(path_name).expanduser().resolve().name

    train_data = GWDataset(train_files, transform, meta_csv=meta_csv_name, path_name=path_name, label_map=label_map)
    val_data = GWDataset(val_files, transform, meta_csv=meta_csv_name, path_name=path_name, label_map=label_map)
    test_data = GWDataset(test_files, transform, meta_csv=meta_csv_name, path_name=path_name, label_map=label_map)

    num_channels = train_data[0][0].shape[0] if isinstance(train_data[0][0], torch.Tensor) else 3
    num_workers = get_safe_dataloader_workers()

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=custom_collate_fn
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=custom_collate_fn
    )
    test_loader = DataLoader(
        test_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=custom_collate_fn
    )

    if return_splits:
        return num_channels, train_loader, val_loader, test_loader, class_weights, (train_files, val_files, test_files)
    return num_channels, train_loader, val_loader, test_loader, class_weights


def prepare_kfold_data(path_name="data"):
    """Prepare deterministically sorted files and labels for k-fold cross validation."""
    all_files = _collect_dataset_files(path_name)
    all_labels = [Path(path).parent.name.lower() for path in all_files]
    return all_files, all_labels


def create_fold_loaders(train_files, val_files, batch_size, path_name="data"):
    """Create data loaders for a specific fold."""
    transform = build_default_transform()
    meta_csv_name = Path(path_name).expanduser().resolve().name

    train_data = GWDataset(train_files, transform, meta_csv=meta_csv_name, path_name=path_name)
    val_data = GWDataset(val_files, transform, meta_csv=meta_csv_name, path_name=path_name)

    num_channels = train_data[0][0].shape[0] if isinstance(train_data[0][0], torch.Tensor) else 3
    num_workers = get_safe_dataloader_workers()

    train_loader = DataLoader(
        train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=custom_collate_fn
    )
    val_loader = DataLoader(
        val_data, batch_size=batch_size, shuffle=False, num_workers=num_workers, collate_fn=custom_collate_fn
    )

    return num_channels, train_loader, val_loader


def get_model(name, num_channels, device, num_classes=3, dropout_rate=dropout):
    if name == "CvT":
        model = create_cvt_model(num_classes=num_classes, num_channels=num_channels, dropout=dropout_rate)
    elif name == "ViT":
        model = create_vit_model(num_classes=num_classes, num_channels=num_channels, dropout=dropout_rate)
    elif name == "ViTLinear":
        model = create_vit_linear_model(num_classes=num_classes, num_channels=num_channels, dropout=dropout_rate)
    elif name == "CNN":
        model = CNN_Model(input_channels=num_channels, dropout=dropout_rate, num_classes=num_classes)
    elif name == "SimpleCNN":
        model = SimpleCNN(input_channels=num_channels, dropout=dropout_rate, num_classes=num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}")

    return model.to(device)


def train_model(model, train_loader, valid_loader, device, epochs, lr, gamma, class_weights=None):
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = StepLR(optimizer, step_size=5, gamma=gamma)
    weight_tensor = class_weights.to(device) if class_weights is not None else None
    criterion = nn.CrossEntropyLoss(reduction="none", weight=weight_tensor, label_smoothing=0.1)

    train_losses, val_losses, train_accs, val_accs = [], [], [], []
    best_state = copy.deepcopy(model.state_dict())
    best_val_loss = float("inf")
    best_val_acc = -1.0
    best_epoch = 0

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_correct = 0
        total_train = 0

        for data, labels, weights, *_ in train_loader:
            data = data.to(device)
            labels = labels.to(device)
            weights = weights.to(device)

            optimizer.zero_grad()
            output = model(data)

            per_sample_loss = criterion(output, labels) * weights
            loss = per_sample_loss.mean()

            loss.backward()
            optimizer.step()

            batch_sz = labels.size(0)
            running_loss += per_sample_loss.sum().item()
            running_correct += (output.argmax(1) == labels).sum().item()
            total_train += batch_sz

        train_losses.append(running_loss / max(1, total_train))
        train_accs.append(running_correct / max(1, total_train))

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        total_val = 0
        with torch.no_grad():
            for data, labels, *_ in valid_loader:
                data, labels = data.to(device), labels.to(device)
                output = model(data)
                per_sample_val_loss = criterion(output, labels)
                batch_sz = labels.size(0)
                val_loss_sum += per_sample_val_loss.sum().item()
                val_correct += (output.argmax(1) == labels).sum().item()
                total_val += batch_sz

        epoch_val_loss = val_loss_sum / max(1, total_val)
        epoch_val_acc = val_correct / max(1, total_val)
        val_losses.append(epoch_val_loss)
        val_accs.append(epoch_val_acc)

        if (epoch_val_loss < best_val_loss) or (
            epoch_val_loss == best_val_loss and epoch_val_acc > best_val_acc
        ):
            best_val_loss = epoch_val_loss
            best_val_acc = epoch_val_acc
            best_epoch = epoch + 1
            best_state = copy.deepcopy(model.state_dict())

        scheduler.step()

        print(
            f"Epoch {epoch + 1}: Train Loss={train_losses[-1]:.4f}, Acc={train_accs[-1]:.4f}; "
            f"Val Loss={epoch_val_loss:.4f}, Acc={epoch_val_acc:.4f}"
        )

    if epochs > 0:
        model.load_state_dict(best_state)
        print(
            f"Restored best validation checkpoint from Epoch {best_epoch}/{epochs} "
            f"(Val Loss={best_val_loss:.4f}, Val Acc={best_val_acc:.4f})."
        )

    return train_losses, val_losses, train_accs, val_accs


def evaluate_model(model, data_loader, device):
    """Evaluate model and return predictions and labels."""
    model.eval()
    all_preds = []
    all_labels = []
    all_file_paths = []

    with torch.no_grad():
        for data, labels, _, file_paths in data_loader:
            data, labels = data.to(device), labels.to(device)
            output = model(data)
            preds = output.argmax(1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_file_paths.extend(file_paths)

    return np.array(all_preds), np.array(all_labels), all_file_paths


def evaluate_and_plot(model, valid_loader, test_loader, device, fold=None, model_name=None, target_class_names=None):
    """Evaluate model on validation and test sets, plot results, and save misclassified files."""
    active_class_names = target_class_names if target_class_names is not None else class_names
    results_dir = Path(f"results/{model_name}_results")

    if fold is not None:
        fold_dir = results_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        results_dir = fold_dir
    else:
        results_dir.mkdir(parents=True, exist_ok=True)

    val_fpr, val_tpr, val_roc_auc, val_labels, val_preds, _, val_misclassified = (
        compute_roc_auc_with_misclassifications(model, valid_loader, device, active_class_names)
    )
    test_fpr, test_tpr, test_roc_auc, test_labels, test_preds, _, test_misclassified = (
        compute_roc_auc_with_misclassifications(model, test_loader, device, active_class_names)
    )

    if fold is not None:
        print(f"\n=== FOLD {fold} RESULTS ===")

    # print_misclassified_files(val_misclassified, "Validation Set")
    # print_misclassified_files(test_misclassified, "Test Set")
    save_misclassified_files_to_txt(val_misclassified, "Validation", results_dir / "misclassified_validation.txt")
    save_misclassified_files_to_txt(test_misclassified, "Test", results_dir / "misclassified_test.txt")

    suffix = f" Fold {fold}" if fold is not None else ""

    plot_roc_curves(val_fpr, val_tpr, val_roc_auc, active_class_names, f" (Validation Set{suffix})", results_dir)
    plot_roc_curves(test_fpr, test_tpr, test_roc_auc, active_class_names, f" (Test Set{suffix})", results_dir)
    plot_confusion_matrix(val_labels, val_preds, active_class_names, f" (Validation Set{suffix})", results_dir)
    plot_confusion_matrix(test_labels, test_preds, active_class_names, f" (Test Set{suffix})", results_dir)

    print("Validation Classification Report:")
    val_report = classification_report(
        val_labels,
        val_preds,
        labels=list(range(len(active_class_names))),
        target_names=active_class_names,
        zero_division=0,
    )
    print(val_report)
    with open(results_dir / "val_classification_report.txt", "w") as f:
        f.write("Validation Classification Report:\n")
        f.write(val_report)

    print("\nTest Classification Report:")
    test_report = classification_report(
        test_labels,
        test_preds,
        labels=list(range(len(active_class_names))),
        target_names=active_class_names,
        zero_division=0,
    )
    print(test_report)
    with open(results_dir / "test_classification_report.txt", "w") as f:
        f.write("Test Classification Report:\n")
        f.write(test_report)

    return val_misclassified, test_misclassified, val_roc_auc, test_roc_auc


def run_kfold_training(args, device, get_model=None, model_name=None):
    """Run k-fold cross validation grouped by sample ID so triplets never leak across folds."""
    print(f"\n{'=' * 50}")
    print(f"Starting {args.k_folds}-Fold Cross Validation")
    print(f"{'=' * 50}")

    all_files, _ = prepare_kfold_data(path_name=args.path_name)
    grouped = defaultdict(list)
    for fpath in all_files:
        grouped[extract_sample_id(fpath)].append(fpath)
    unique_ids = sorted(grouped.keys())

    train_val_ids, test_ids = train_test_split(
        unique_ids, test_size=0.2, random_state=args.seed, shuffle=True
    )
    test_id_set = set(test_ids)
    test_files = [p for sid in unique_ids if sid in test_id_set for p in grouped[sid]]

    kf = KFold(n_splits=args.k_folds, shuffle=True, random_state=args.seed)

    fold_results = {
        "val_accuracies": [],
        "test_accuracies": [],
        "val_roc_aucs": [],
        "train_losses_all": [],
        "val_losses_all": [],
        "train_accs_all": [],
        "val_accs_all": [],
        "roc_data": [],
    }

    transform = build_default_transform()
    meta_csv_name = Path(args.path_name).expanduser().resolve().name
    test_data = GWDataset(test_files, transform, meta_csv=meta_csv_name, path_name=args.path_name)
    test_loader = DataLoader(
        test_data,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=get_safe_dataloader_workers(),
        collate_fn=custom_collate_fn,
    )

    dropout_rate = getattr(args, "dropout", dropout)

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_val_ids)):
        train_id_set = {train_val_ids[i] for i in train_idx}
        val_id_set = {train_val_ids[i] for i in val_idx}
        train_files_fold = [p for sid in train_val_ids if sid in train_id_set for p in grouped[sid]]
        val_files_fold = [p for sid in train_val_ids if sid in val_id_set for p in grouped[sid]]

        train_labels_fold = filenames_to_label_indices(train_files_fold)
        counts = Counter(train_labels_fold)
        total = sum(counts.values())
        class_weights = torch.tensor([total / counts[i] for i in range(3)], dtype=torch.float32)
        if torch.all(class_weights == class_weights[0]):
            class_weights = None

        num_channels, train_loader, val_loader = create_fold_loaders(
            train_files_fold, val_files_fold, args.batch_size, path_name=args.path_name
        )

        print(f"\n{'=' * 30}")
        print(f"FOLD {fold + 1}/{args.k_folds}")
        print(f"{'=' * 30}")

        model = get_model(
            name=args.model, num_channels=num_channels, device=device, dropout_rate=dropout_rate
        )

        print(f"Training fold {fold + 1}...")
        print(f"Train samples: {len(train_files_fold)}, Val samples: {len(val_files_fold)}")

        train_losses, val_losses, train_accs, val_accs = train_model(
            model,
            train_loader,
            val_loader,
            device,
            args.epochs,
            args.lr,
            args.gamma,
            class_weights=class_weights,
        )

        # Save fold checkpoint immediately before plotting so weights are never lost on plot error.
        model_path = f"models/{args.model_file_name.split('.')[0]}_fold_{fold + 1}.pth"
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), model_path)
        save_split_manifest(
            model_path,
            args.path_name,
            args.seed,
            train_files_fold,
            val_files_fold,
            test_files,
            num_classes=3,
        )
        print(f"Model for fold {fold + 1} saved to {model_path}")

        fold_results["train_losses_all"].append(train_losses)
        fold_results["val_losses_all"].append(val_losses)
        fold_results["train_accs_all"].append(train_accs)
        fold_results["val_accs_all"].append(val_accs)

        val_misclassified, test_misclassified, val_roc_auc, _test_roc_auc = evaluate_and_plot(
            model, val_loader, test_loader, device, fold=fold + 1, model_name=model_name
        )
        test_preds, test_true, _ = evaluate_model(model, test_loader, device)
        test_accuracy = float(np.mean(test_preds == test_true))

        val_fpr, val_tpr, val_roc_auc_detailed, val_true, val_pred, _, _ = (
            compute_roc_auc_with_misclassifications(model, val_loader, device, class_names)
        )
        best_val_acc = float(np.mean(val_pred == val_true))

        fold_results["roc_data"].append((val_fpr, val_tpr, val_roc_auc_detailed))
        fold_results["val_accuracies"].append(best_val_acc)
        fold_results["test_accuracies"].append(test_accuracy)
        fold_results["val_roc_aucs"].append(val_roc_auc)

        fold_dir = Path(f"results/{model_name}_results") / f"fold_{fold + 1}"
        plot_training_curves(train_losses, val_losses, train_accs, val_accs, fold_dir)

        print(f"Fold {fold + 1} - Best Val Accuracy: {best_val_acc:.4f}")
        print(f"Fold {fold + 1} - Val misclassifications: {len(val_misclassified)}")
        print(f"Fold {fold + 1} - Test misclassifications: {len(test_misclassified)}")

    print(f"\n{'=' * 50}")
    print("K-FOLD CROSS VALIDATION SUMMARY")
    print(f"{'=' * 50}")

    val_acc_mean = np.mean(fold_results["val_accuracies"])
    val_acc_std = np.std(fold_results["val_accuracies"])

    print(f"Validation Accuracy: {val_acc_mean:.4f} ± {val_acc_std:.4f}")
    print(f"Individual fold accuracies: {[f'{acc:.4f}' for acc in fold_results['val_accuracies']]}")

    plot_kfold_roc_curves(fold_results, Path(f"results/{model_name}_results"), class_names)

    summary_path = Path(f"./results/{model_name}_results/kfold_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"K-Fold Cross Validation Summary ({args.k_folds} folds)\n")
        f.write(f"{'=' * 50}\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Epochs: {args.epochs}\n")
        f.write(f"Learning Rate: {args.lr}\n")
        f.write(f"Batch Size: {args.batch_size}\n")
        f.write(f"Seed: {args.seed}\n\n")
        f.write(f"Validation Accuracy: {val_acc_mean:.4f} ± {val_acc_std:.4f}\n")
        f.write(f"Individual fold accuracies: {fold_results['val_accuracies']}\n\n")

        if any(k.startswith("mean_auc_") for k in fold_results):
            f.write("ROC AUC Summary:\n")
            f.write("-" * 20 + "\n")
            for cname in class_names:
                class_key = cname.lower().replace(" ", "_").replace("-", "_")
                if f"mean_auc_{class_key}" in fold_results:
                    mean_auc = fold_results[f"mean_auc_{class_key}"]
                    std_auc = fold_results[f"std_auc_{class_key}"]
                    f.write(f"{cname}: {mean_auc:.4f} ± {std_auc:.4f}\n")

    plot_average_training_curves(fold_results, Path(f"results/{model_name}_results"))

    return fold_results
