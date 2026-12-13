# train_cnn.py

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset, DataLoader
from sklearn.model_selection import KFold
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from models.cnn import CNNBinaryClassifier
from utils.checkpoint import save_checkpoint, load_checkpoint, resolve_run_dir
from torch.optim.lr_scheduler import ReduceLROnPlateau
from utils.early_stopping import EarlyStopping
from utils.metrics import log_metrics
from data_loader.utils import load_dataset_by_name
from utils.scheduler import get_scheduler
from utils.visual import save_plots
from utils.logger import init_logger, write_log
from tqdm import tqdm, trange
import wandb


def run_train_cnn(config):
    dataset_name = config["dataset"]["name"]  # Ex: "fashion-mnist", "cifar10", "svhn"
    base_exp_name = config.get("experiment_name", "default_exp")
    EXPERIMENT_NAME = f"{dataset_name}_{base_exp_name}"

    BASE_SAVE_DIR = os.path.join("engine/checkpoints", "cnn", EXPERIMENT_NAME)
    RESUME = config.get("training", {}).get("resume", False)
    SAVE_DIR = resolve_run_dir(BASE_SAVE_DIR, resume=RESUME)
    CHECKPOINT_DIR = os.path.join(SAVE_DIR, "folds")
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    if torch.cuda.is_available():
        # 1. Option la plus rapide : NVIDIA CUDA
        DEVICE = torch.device("cuda")
        print("Utilisation du périphérique: CUDA (NVIDIA)")
    elif hasattr(torch, 'xpu') and torch.xpu.is_available():
        # 2. Option intermédiaire : Intel XPU (Arc, Xe)
        DEVICE = torch.device("xpu")
        print("Utilisation du périphérique: XPU (Intel)")
    else:
        # 3. Option de dernier recours : CPU
        DEVICE = torch.device("cpu")
        print("Utilisation du périphérique: CPU (Générique)")
        
    BATCH_SIZE = config["training"]["batch_size"]
    EPOCHS = config["training"]["epochs"]
    LR = config["training"]["learning_rate"]
    KFOLD = config["training"]["kfold"]
    PATIENCE = config["training"]["early_stopping"]
    SCHEDULER_TYPE = config["training"].get("scheduler", "none")
    SCHEDULER_PARAMS = config["training"].get("scheduler_params", {})
    IN_CHANNELS = config['model']['in_channels']
    CONV_CHANNELS = config['model'].get('conv_channels')
    HIDDEN_SIZES = config['model'].get('hidden_sizes')

    dataset_cfg = config.get("dataset", {})
    train_dataset, test_dataset = load_dataset_by_name(
        name=dataset_cfg.get("name"),
        batch_size=BATCH_SIZE,
        binary_classes=dataset_cfg.get("binary_classes", [3, 8]),
        grayscale=dataset_cfg.get("grayscale", config.get("model", {}).get("grayscale"))
    )
    print(f"Nombre d'exemples chargés dans train_dataset : {len(train_dataset)}")

    kfold = KFold(n_splits=KFOLD, shuffle=True, random_state=42)
    test_f1_scores = []

    for fold, (train_idx, val_idx) in enumerate(kfold.split(train_dataset)):
        print(f"[Fold {fold}] Starting training...")
        wandb.define_metric(f"fold_{fold}/epoch")
        wandb.define_metric(f"fold_{fold}/*", step_metric=f"fold_{fold}/epoch")

        writer = SummaryWriter(log_dir=os.path.join(SAVE_DIR, f"fold_{fold}"))
        early_stopping = EarlyStopping(patience=PATIENCE)

        log_path, log_file = init_logger(os.path.join(SAVE_DIR, "logs"), fold)
        write_log(log_file, f"[Fold {fold}] CNN Training Log\n")

        train_subset = Subset(train_dataset, train_idx)
        val_subset = Subset(train_dataset, val_idx)

        train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE)

        model = CNNBinaryClassifier(
            in_channels=IN_CHANNELS,
            conv_channels=CONV_CHANNELS,
            hidden_sizes=HIDDEN_SIZES,
            dropout=config['model'].get('dropout', 0.3),
        ).to(DEVICE)
        optimizer = optim.Adam(model.parameters(), lr=LR)
        scheduler = get_scheduler(optimizer, SCHEDULER_TYPE, SCHEDULER_PARAMS)
        criterion = nn.BCELoss()

        start_epoch = 0
        best_f1, best_epoch = -1.0, 0
        if RESUME:
            try:
                model, optimizer, start_epoch, best_f1 = load_checkpoint(
                    model, optimizer, CHECKPOINT_DIR, fold, map_location=DEVICE
                )
                print(f"Resuming from epoch {start_epoch} (best_f1={best_f1:.4f})")
            except FileNotFoundError:
                print("No checkpoint found, starting from scratch")

        loss_history, f1_history = [], []
        stopped_early = False

        for epoch in trange(start_epoch, EPOCHS, desc=f"[Fold {fold}] CNN Training"):
            model.train()
            total_loss = 0
            for batch_X, batch_y in tqdm(train_loader, desc=f"[Fold {fold}] Batches"):
                batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                optimizer.zero_grad()
                outputs = model(batch_X).squeeze()
                batch_y = batch_y.view(-1).float()
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            model.eval()
            y_true, y_pred, y_probs = [], [], []
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                    preds_logits = model(batch_X).squeeze()
                    preds = (preds_logits >= 0.5).float()
                    y_true.extend(batch_y.tolist())
                    y_pred.extend(preds.cpu().tolist())
                    y_probs.extend(preds_logits.cpu().tolist())

            acc, f1, precision, recall = log_metrics(y_true, y_pred)
            try:
                auc = roc_auc_score(y_true, y_probs)
            except ValueError:
                auc = 0.0
            bal_acc = balanced_accuracy_score(y_true, y_pred)
            train_loss = total_loss / len(train_loader)
            current_lr = optimizer.param_groups[0]["lr"]

            writer.add_scalar("Loss/train", train_loss, epoch)
            writer.add_scalar("F1/val", f1, epoch)
            writer.add_scalar("Accuracy/val", acc, epoch)
            writer.add_scalar("Precision/val", precision, epoch)
            writer.add_scalar("Recall/val", recall, epoch)
            writer.add_scalar("BalancedAccuracy/val", bal_acc, epoch)
            writer.add_scalar("AUC/val", auc, epoch)

            wandb.log({
                f"fold_{fold}/epoch": epoch,
                f"fold_{fold}/train/loss": train_loss,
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
                f"[Epoch {epoch}] Loss: {train_loss:.4f} | LR: {current_lr:.2e} | F1: {f1:.4f} | Acc: {acc:.4f} | "
                f"Balanced Accuracy: {bal_acc:.4f} | AUC: {auc:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f}"
            )

            loss_history.append(train_loss)
            f1_history.append(f1)

            print(
                f"[Fold {fold}][Epoch {epoch}] Loss: {train_loss:.4f} | LR: {current_lr:.2e} | F1: {f1:.4f} | "
                f"Acc: {acc:.4f} | Balanced Accuracy: {bal_acc:.4f} | AUC: {auc:.4f}"
            )

            if f1 > best_f1:
                best_f1 = f1
                best_epoch = epoch
                save_checkpoint(model, optimizer, epoch, CHECKPOINT_DIR, fold, best_f1)
                write_log(log_file, f"[Epoch {epoch}] New best F1: {f1:.4f} (Saved model)")

            if early_stopping(f1):
                print("Early stopping triggered.")
                write_log(log_file, f"Early stopping triggered at epoch {epoch}")
                stopped_early = True
                break

            if scheduler:
                if isinstance(scheduler, ReduceLROnPlateau):
                    scheduler.step(f1)
                else:
                    scheduler.step()

        wandb.run.summary[f"fold_{fold}/best_f1"] = best_f1
        wandb.run.summary[f"fold_{fold}/best_epoch"] = best_epoch

        save_plots(fold, loss_history, f1_history, os.path.join(SAVE_DIR, "plots"))
        writer.close()

        write_log(log_file, f"\n[Fold {fold}] Best F1: {best_f1:.4f} at epoch {best_epoch}")
        if stopped_early:
            write_log(log_file, f"Training stopped early before reaching max epochs ({EPOCHS})\n")
        else:
            write_log(log_file, f"Training completed full {EPOCHS} epochs\n")

        # Évaluation finale sur test set
        if test_dataset is not None:
            print(f"[Fold {fold}] Loading best model and evaluating on test set...")
            try:
                model, _, _, _ = load_checkpoint(model, None, CHECKPOINT_DIR, fold, map_location=DEVICE)
            except FileNotFoundError:
                print(f"[Fold {fold}] Aucun checkpoint trouvé; évaluation du test set avec le dernier modèle entraîné.")

            model.eval()
            y_test_true, y_test_pred, y_test_probs = [], [], []

            test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)
            with torch.no_grad():
                for batch_X, batch_y in test_loader:
                    batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
                    outputs = model(batch_X).squeeze()
                    preds = (outputs >= 0.5).float()
                    y_test_true.extend(batch_y.tolist())
                    y_test_pred.extend(preds.cpu().tolist())
                    y_test_probs.extend(outputs.cpu().tolist())

            acc, f1, precision, recall = log_metrics(y_test_true, y_test_pred)
            try:
                auc = roc_auc_score(y_test_true, y_test_probs)
            except ValueError:
                auc = float('nan')
            balanced_acc = balanced_accuracy_score(y_test_true, y_test_pred)

            print(
                f"[Fold {fold}] Test Accuracy: {acc:.4f} | F1: {f1:.4f} | Precision: {precision:.4f} | "
                f"Recall: {recall:.4f} | AUC: {auc:.4f} | Balanced Accuracy: {balanced_acc:.4f}"
            )
            write_log(
                log_file,
                f"\n[Fold {fold}] Test Accuracy: {acc:.4f} | F1: {f1:.4f} | Precision: {precision:.4f} | "
                f"Recall: {recall:.4f} | AUC: {auc:.4f} | Balanced Accuracy: {balanced_acc:.4f}"
            )

            test_f1_scores.append(f1)
            wandb.log({
                f"fold_{fold}/test/f1": f1,
                f"fold_{fold}/test/accuracy": acc,
                f"fold_{fold}/test/precision": precision,
                f"fold_{fold}/test/recall": recall,
                f"fold_{fold}/test/auc": auc,
                f"fold_{fold}/test/balanced_accuracy": balanced_acc,
            })

            log_file.close()

    if test_f1_scores:
        f1_mean = float(np.mean(test_f1_scores))
        f1_std = float(np.std(test_f1_scores))
        wandb.run.summary["test/f1_mean"] = f1_mean
        wandb.run.summary["test/f1_std"] = f1_std
        wandb.log({"test/f1_mean": f1_mean, "test/f1_std": f1_std})
        print(f"Mean Test F1 over {len(test_f1_scores)} folds: {f1_mean:.4f} +/- {f1_std:.4f}")

    print("CNN Training and evaluation complete.")
