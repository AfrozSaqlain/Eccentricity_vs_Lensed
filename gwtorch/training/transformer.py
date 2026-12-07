import argparse
import os
from pathlib import Path

import torch

from gwtorch.modules.general_utils import plot_training_curves
from gwtorch.modules.ml_utils import (
    evaluate_and_plot,
    get_model,
    load_all_data,
    run_kfold_training,
    save_split_manifest,
    seed_everything,
    setup_directories,
    train_model,
)

# ----------------- Constants -----------------
RANDOM_SEED = 42
BATCH_SIZE = 512
EPOCHS = 20
LR = 3e-5
GAMMA = 0.7
DROPOUT = 0.2
K_FOLDS = 5


def parse_args():
    parser = argparse.ArgumentParser(description="Train Transformer for GW classification")
    parser.add_argument("--model", type=str, default="ViT", choices=["CvT", "ViT", "ViTLinear"], help="Model to train")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--gamma", type=float, default=GAMMA)
    parser.add_argument("--dropout", type=float, default=DROPOUT)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--model-file-name",
        type=str,
        default="vit_model",
        help="Model will be saved in models directory with extension .pth",
    )
    parser.add_argument("--k-folds", type=int, default=K_FOLDS, help="Number of folds for k-fold cross validation")
    parser.add_argument(
        "--use-kfold",
        action="store_true",
        help="Use k-fold cross validation instead of single train/val/test split",
    )
    parser.add_argument("--path-name", type=str, default="data", help='Path to the dataset directory. Default is "data".')
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from existing checkpoint if found (default: train from scratch).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    setup_directories(model_name=args.model)
    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Using device: {device}")

    if args.use_kfold:
        run_kfold_training(args, device, get_model=get_model, model_name=args.model)
        print("\nK-fold cross validation completed!")
        return

    print("\nRunning single grouped train/validation/test split...")
    num_channels, train_loader, valid_loader, test_loader, class_weights, splits = load_all_data(
        path_name=args.path_name,
        seed=args.seed,
        batch_size=args.batch_size,
        num_classes=3,
        return_splits=True,
    )
    train_files, val_files, test_files = splits

    model = get_model(name=args.model, num_channels=num_channels, device=device, dropout_rate=args.dropout)

    stem = args.model_file_name[:-4] if args.model_file_name.endswith(".pth") else args.model_file_name
    ckpt_path = f"models/{stem}.pth"
    if os.path.exists(ckpt_path):
        if args.resume:
            print(f"Resuming from checkpoint: {ckpt_path}\n")
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
        else:
            print(f"Existing checkpoint found at {ckpt_path}; training from scratch (pass --resume to warm-start).\n")
    else:
        print("No pretrained model found. Training from scratch...\n")

    if torch.all(class_weights == class_weights[0]):
        class_weights = None
        print(f"Found all class samples to be equal. Setting class weights to {class_weights}")

    train_losses, val_losses, train_accs, val_accs = train_model(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        gamma=args.gamma,
        class_weights=class_weights,
    )

    # Save checkpoint and split manifest immediately so weights are never lost if plotting fails.
    torch.save(model.state_dict(), ckpt_path)
    manifest_path = save_split_manifest(
        ckpt_path, args.path_name, args.seed, train_files, val_files, test_files, num_classes=3
    )
    print(f"Model saved to {ckpt_path} (split manifest: {manifest_path})")

    val_misclassified, test_misclassified, _, _ = evaluate_and_plot(
        model=model,
        valid_loader=valid_loader,
        test_loader=test_loader,
        device=device,
        model_name=args.model,
    )

    plot_training_curves(
        train_losses, val_losses, train_accs, val_accs, Path(f"results/{args.model}_results")
    )

    print("\nTraining complete. Summary:")
    print(f"Validation misclassifications: {len(val_misclassified)}")
    print(f"Test misclassifications: {len(test_misclassified)}")


if __name__ == "__main__":
    main()
