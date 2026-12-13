# train_cnn.py

from models.cnn import CNNBinaryClassifier
from trainer import train_kfold


def _build_model(config, input_size):
    model_cfg = config.get("model", {})
    return CNNBinaryClassifier(
        in_channels=model_cfg["in_channels"],
        conv_channels=model_cfg.get("conv_channels"),
        hidden_sizes=model_cfg.get("hidden_sizes"),
        dropout=model_cfg.get("dropout", 0.3),
    )


def run_train_cnn(config):
    return train_kfold(
        config=config,
        model_builder=_build_model,
        model_dir="cnn",
        display_name="CNN",
        flatten=False,
        drop_last=False,
        use_loader_options=False,
        subset_size=None,
        default_binary_classes=(3, 8),
    )
