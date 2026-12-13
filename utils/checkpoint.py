# utils/checkpoint.py
# Version: 3.0

import os
import torch
import numpy as np

try:
    from torch.serialization import add_safe_globals
except ImportError:
    def add_safe_globals(globals_list):
        pass


def get_checkpoint_path(checkpoint_dir, fold):
    return os.path.join(checkpoint_dir, f"fold_{fold}_best_model.pt")


def save_checkpoint(model, optimizer, epoch, checkpoint_dir, fold, best_val_loss, best_f1=None):
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = get_checkpoint_path(checkpoint_dir, fold)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": float(best_val_loss),
    }
    if best_f1 is not None:
        payload["best_f1"] = float(best_f1)
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(model, optimizer, checkpoint_dir, fold, map_location=None):
    """Load the best checkpoint for a fold without deleting anything on error.

    Returns (model, optimizer, start_epoch, best_val_loss).
    """
    checkpoint_path = get_checkpoint_path(checkpoint_dir, fold)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if hasattr(np, "core") and hasattr(np.core, "multiarray"):
        add_safe_globals([np.core.multiarray.scalar])

    checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    start_epoch = int(checkpoint["epoch"]) + 1
    best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
    return model, optimizer, start_epoch, best_val_loss


def resolve_run_dir(base_dir, resume=False):
    """Return a run directory under base_dir.

    - resume=False: create a fresh timestamped run directory so previous
      checkpoints are never reused or overwritten.
    - resume=True: return the latest run_* directory containing a folds/
      subdir, or base_dir itself if it contains folds/.
    """
    import time
    import uuid

    if resume:
        if os.path.isdir(base_dir):
            run_dirs = sorted(
                d for d in os.listdir(base_dir)
                if d.startswith("run_") and os.path.isdir(os.path.join(base_dir, d, "folds"))
            )
            if run_dirs:
                return os.path.join(base_dir, run_dirs[-1])
            if os.path.isdir(os.path.join(base_dir, "folds")):
                return base_dir
        raise FileNotFoundError(f"Aucun checkpoint existant trouvé à reprendre dans : {base_dir}")

    run_id = f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    run_dir = os.path.join(base_dir, run_id)
    os.makedirs(os.path.join(run_dir, "folds"), exist_ok=True)
    return run_dir
