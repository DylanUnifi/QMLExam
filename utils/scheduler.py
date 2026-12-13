# utils/scheduler.py
# Version: 2.1

from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR


def get_scheduler(optimizer, name, params=None):
    """Create a learning rate scheduler from config.

    Supported names (case-insensitive):
      - "none" (or None / "")
      - "steplr"
      - "plateau" (ReduceLROnPlateau, mode="min" on validation BCE loss)
    """
    if name is None:
        return None

    norm_name = str(name).strip().lower()
    if norm_name in {"", "none"}:
        return None

    params = params or {}

    if norm_name == "steplr":
        return StepLR(
            optimizer,
            step_size=params.get("step_size", 10),
            gamma=params.get("gamma", 0.5),
        )

    if norm_name == "plateau":
        return ReduceLROnPlateau(
            optimizer,
            mode=params.get("mode", "min"),
            factor=params.get("factor", 0.5),
            patience=params.get("patience", 2),
            min_lr=float(params.get("min_lr", 1e-6)),
        )

    raise ValueError(
        f"Scheduler inconnu : '{name}'. Options supportées : 'none', 'steplr', 'plateau'."
    )
