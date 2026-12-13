# train_classical_mlp.py

from models.classical import MLPBinaryClassifier
from trainer import train_kfold


def _build_model(config, input_size):
    model_cfg = config.get("model", {})
    return MLPBinaryClassifier(
        input_size=input_size,
        hidden_sizes=model_cfg.get("hidden_sizes"),
        dropout=model_cfg.get("dropout", 0.3),
    )


def run_train_classical_mlp(config):
    return train_kfold(
        config=config,
        model_builder=_build_model,
        model_dir="classical",
        display_name="Classical MLP",
        flatten=True,
        drop_last=False,
        use_loader_options=False,
        subset_size=None,
        default_binary_classes=(3, 8),
    )
