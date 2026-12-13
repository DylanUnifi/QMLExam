# trainer.py
# Unified K-Fold PyTorch training and evaluation loop for classical and hybrid quantum models.

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold
from tqdm import tqdm, trange
import wandb

from data_loader.utils import load_dataset_by_name
from utils.checkpoint import load_checkpoint, resolve_run_dir, save_checkpoint
from utils.early_stopping import EarlyStopping
from utils.logger import init_logger, write_log
from utils.metrics import log_metrics
from utils.scheduler import get_scheduler
from utils.visual import save_plots


def get_device():
    if torch.cuda.is_available():
        print("Utilisation du périphérique: CUDA (NVIDIA)")
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        print("Utilisation du périphérique: XPU (Intel)")
        return torch.device("xpu")
    print("Utilisation du périphérique: CPU (Générique)")
    return torch.device("cpu")


def evaluate(model, loader, device, criterion, flatten=False, auc_nan_on_error=False):
    """Evaluate a binary classifier returning (val_loss, acc, f1, precision, recall, auc, bal_acc)."""
    model.eval()
    total_loss = 0.0
    total_samples = 0
    y_true, y_pred, y_probs = [], [], []
    with torch.no_grad():
        for batch_X, batch_y in loader:
            if flatten:
                batch_X = batch_X.view(batch_X.size(0), -1)
            batch_X = batch_X.to(device)
            batch_y_dev = batch_y.view(-1).float().to(device)
            probs = model(batch_X).squeeze()
            if probs.ndim == 0:
                probs = probs.unsqueeze(0)
            loss = criterion(probs, batch_y_dev)
            n = batch_y_dev.size(0)
            total_loss += loss.item() * n
            total_samples += n
            preds = (probs >= 0.5).float()
            y_true.extend(batch_y.tolist())
            y_pred.extend(preds.cpu().tolist())
            y_probs.extend(probs.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    acc, f1, precision, recall = log_metrics(y_true, y_pred)
    try:
        auc = roc_auc_score(y_true, y_probs)
    except ValueError:
        auc = float("nan") if auc_nan_on_error else 0.0
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    return avg_loss, acc, f1, precision, recall, auc, bal_acc


def train_kfold(
    config,
    model_builder,
    model_dir,
    display_name,
    flatten=False,
    drop_last=False,
    use_loader_options=False,
    subset_size=None,
    default_binary_classes=(3, 8),
):
    """Run unified K-Fold training, checkpointing, TensorBoard, W&B logging, and test evaluation."""
    dataset_cfg = config.get("dataset", {})
    dataset_name = dataset_cfg.get("name")
    base_exp_name = config.get("experiment_name", "default_exp")
    experiment_name = f"{dataset_name}_{base_exp_name}"

    training_cfg = config.get("training", {})
    batch_size = training_cfg["batch_size"]
    epochs = training_cfg["epochs"]
    lr = training_cfg["learning_rate"]
    kfold_splits = training_cfg["kfold"]
    patience = training_cfg["early_stopping"]
    scheduler_type = training_cfg.get("scheduler", "none")
    scheduler_params = training_cfg.get("scheduler_params", {})
    resume = training_cfg.get("resume", False)

    base_save_dir = os.path.join("engine/checkpoints", model_dir, experiment_name)
    save_dir = resolve_run_dir(base_save_dir, resume=resume)
    checkpoint_dir = os.path.join(save_dir, "folds")
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = get_device()

    train_dataset, test_dataset = load_dataset_by_name(
        name=dataset_name,
        batch_size=batch_size,
        binary_classes=dataset_cfg.get("binary_classes", list(default_binary_classes)),
        grayscale=dataset_cfg.get("grayscale", config.get("model", {}).get("grayscale")),
    )

    if subset_size is not None:
        full_len = len(train_dataset)
        actual_size = min(subset_size, full_len)
        train_dataset = Subset(train_dataset, indices=range(actual_size))
        print(f"Dataset subset created: {len(train_dataset)} samples (Original: {full_len})")
    else:
        print(f"Nombre d'exemples chargés dans train_dataset : {len(train_dataset)}")

    def build_loader(dataset, shuffle=False, drop_last_flag=False):
        if not use_loader_options:
            return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last_flag)

        num_workers = training_cfg.get("num_workers", 0)
        pin_memory = training_cfg.get("pin_memory", False)
        prefetch_factor = training_cfg.get("prefetch_factor", None)
        persistent_workers = training_cfg.get("persistent_workers", False) if num_workers > 0 else False

        loader_kwargs = {
            "batch_size": batch_size,
            "shuffle": shuffle,
            "drop_last": drop_last_flag,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "persistent_workers": persistent_workers,
        }
        if prefetch_factor is not None and num_workers > 0:
            loader_kwargs["prefetch_factor"] = prefetch_factor
        return DataLoader(dataset, **loader_kwargs)

    sample_X, _ = train_dataset[0]
    input_size = sample_X.numel()

    kfold = KFold(n_splits=kfold_splits, shuffle=True, random_state=42)
    test_f1_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_dataset)):
        print(f"[Fold {fold}] Starting {display_name} training...")
        wandb.define_metric(f"fold_{fold}/epoch")
        wandb.define_metric(f"fold_{fold}/*", step_metric=f"fold_{fold}/epoch")

        writer = SummaryWriter(log_dir=os.path.join(save_dir, f"fold_{fold}"))
        early_stopping = EarlyStopping(patience=patience, mode="min")
        _, log_file = init_logger(os.path.join(save_dir, "logs"), fold)
        write_log(log_file, f"[Fold {fold}] {display_name} Training Log\n")

        train_loader = build_loader(Subset(train_dataset, train_idx), shuffle=True, drop_last_flag=drop_last)
        val_loader = build_loader(Subset(train_dataset, val_idx))

        model = model_builder(config, input_size).to(device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        scheduler = get_scheduler(optimizer, scheduler_type, scheduler_params)
        criterion = nn.BCELoss()

        start_epoch = 0
        best_val_loss, best_f1, best_epoch = float("inf"), 0.0, 0
        if resume:
            try:
                model, optimizer, start_epoch, best_val_loss = load_checkpoint(
                    model, optimizer, checkpoint_dir, fold, map_location=device
                )
                early_stopping.best_score = best_val_loss
                print(f"Resuming from epoch {start_epoch} (best_val_loss={best_val_loss:.4f})")
            except FileNotFoundError:
                print(f"[Fold {fold}] Aucun checkpoint trouvé; démarrage à zéro.")

        loss_history, f1_history = [], []
        stopped_early = False

        for epoch in trange(start_epoch, epochs, desc=f"[Fold {fold}] {display_name} Training"):
            model.train()
            total_loss = 0.0
            for batch_X, batch_y in tqdm(train_loader, desc=f"[Fold {fold}] Batches"):
                if flatten:
                    batch_X = batch_X.view(batch_X.size(0), -1)
                batch_X, batch_y = batch_X.to(device), batch_y.to(device)
                optimizer.zero_grad()
                outputs = model(batch_X).squeeze()
                batch_y = batch_y.view(-1).float()
                if outputs.ndim == 0:
                    outputs = outputs.unsqueeze(0)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            val_loss, acc, f1, precision, recall, auc, bal_acc = evaluate(
                model, val_loader, device, criterion, flatten=flatten
            )
            train_loss = total_loss / len(train_loader)
            current_lr = optimizer.param_groups[0]["lr"]

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("Loss/val", val_loss, epoch)
            writer.add_scalar("F1/val", f1, epoch)
            writer.add_scalar("Accuracy/val", acc, epoch)
            writer.add_scalar("Precision/val", precision, epoch)
            writer.add_scalar("Recall/val", recall, epoch)
            writer.add_scalar("BalancedAccuracy/val", bal_acc, epoch)
            writer.add_scalar("AUC/val", auc, epoch)

            wandb.log({
                f"fold_{fold}/epoch": epoch,
                f"fold_{fold}/train/loss": train_loss,
                f"fold_{fold}/val/loss": val_loss,
                f"fold_{fold}/val/f1": f1,
                f"fold_{fold}/val/accuracy": acc,
                f"fold_{fold}/val/precision": precision,
                f"fold_{fold}/val/recall": recall,
                f"fold_{fold}/val/balanced_accuracy": bal_acc,
                f"fold_{fold}/val/auc": auc,
                f"fold_{fold}/lr": current_lr,
            })

            write_log(
                log_file,
                f"[Epoch {epoch}] TrainLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | LR: {current_lr:.2e} | "
                f"F1: {f1:.4f} | Acc: {acc:.4f} | Balanced Accuracy: {bal_acc:.4f} | AUC: {auc:.4f} | "
                f"Prec: {precision:.4f} | Rec: {recall:.4f}"
            )

            loss_history.append(train_loss)
            f1_history.append(f1)

            print(
                f"[Fold {fold}][Epoch {epoch}] TrainLoss: {train_loss:.4f} | ValLoss: {val_loss:.4f} | "
                f"LR: {current_lr:.2e} | F1: {f1:.4f} | Acc: {acc:.4f} | Balanced Accuracy: {bal_acc:.4f} | AUC: {auc:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_f1 = f1
                best_epoch = epoch
                save_checkpoint(model, optimizer, epoch, checkpoint_dir, fold, best_val_loss, best_f1=best_f1)
                write_log(log_file, f"[Epoch {epoch}] New best ValLoss: {val_loss:.4f} (F1: {f1:.4f}, Saved model)")

            if early_stopping(val_loss):
                print("Early stopping triggered.")
                write_log(log_file, f"Early stopping triggered at epoch {epoch}")
                stopped_early = True
                break

            if scheduler:
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(val_loss)
                else:
                    scheduler.step()

        wandb.run.summary[f"fold_{fold}/best_val_loss"] = best_val_loss
        wandb.run.summary[f"fold_{fold}/best_f1"] = best_f1
        wandb.run.summary[f"fold_{fold}/best_epoch"] = best_epoch

        save_plots(fold, loss_history, f1_history, os.path.join(save_dir, "plots"))
        writer.close()

        write_log(log_file, f"\n[Fold {fold}] Best ValLoss: {best_val_loss:.4f} (F1: {best_f1:.4f}) at epoch {best_epoch}")
        write_log(
            log_file,
            f"Training {'stopped early' if stopped_early else 'completed full'} {epochs} epochs\n",
        )

        if test_dataset is not None:
            print(f"[Fold {fold}] Loading best model and evaluating on test set...")
            try:
                model, _, _, _ = load_checkpoint(model, None, checkpoint_dir, fold, map_location=device)
            except FileNotFoundError:
                print(f"[Fold {fold}] Aucun checkpoint trouvé; évaluation du test set annulée pour ce fold.")
                log_file.close()
                continue

            test_loader = build_loader(test_dataset)
            test_loss, acc, f1, precision, recall, auc, bal_acc = evaluate(
                model, test_loader, device, criterion, flatten=flatten, auc_nan_on_error=True
            )

            print(
                f"[Fold {fold}] Test Loss: {test_loss:.4f} | Accuracy: {acc:.4f} | F1: {f1:.4f} | "
                f"Precision: {precision:.4f} | Recall: {recall:.4f} | AUC: {auc:.4f} | Balanced Accuracy: {bal_acc:.4f}"
            )
            write_log(
                log_file,
                f"\n[Fold {fold}] Test Loss: {test_loss:.4f} | Accuracy: {acc:.4f} | F1: {f1:.4f} | "
                f"Precision: {precision:.4f} | Recall: {recall:.4f} | AUC: {auc:.4f} | Balanced Accuracy: {bal_acc:.4f}",
            )

            test_f1_scores.append(f1)
            wandb.log({
                f"fold_{fold}/test/loss": test_loss,
                f"fold_{fold}/test/f1": f1,
                f"fold_{fold}/test/accuracy": acc,
                f"fold_{fold}/test/precision": precision,
                f"fold_{fold}/test/recall": recall,
                f"fold_{fold}/test/auc": auc,
                f"fold_{fold}/test/balanced_accuracy": bal_acc,
            })

        log_file.close()

    if test_f1_scores:
        f1_mean = float(np.mean(test_f1_scores))
        f1_std = float(np.std(test_f1_scores))
        wandb.run.summary["test/f1_mean"] = f1_mean
        wandb.run.summary["test/f1_std"] = f1_std
        wandb.log({"test/f1_mean": f1_mean, "test/f1_std": f1_std})
        print(f"Mean Test F1 over {len(test_f1_scores)} folds: {f1_mean:.4f} +/- {f1_std:.4f}")

    print(f"{display_name} training and evaluation complete.")
