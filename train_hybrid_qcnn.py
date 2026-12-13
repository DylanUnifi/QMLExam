# train_hybrid_qcnn.py

from models.hybrid_qcnn import HybridQCNNBinaryClassifier
from trainer import train_kfold


def _build_model(config, input_size):
    model_cfg = config.get("model", {})
    quantum_cfg = config.get("quantum", {})
    return HybridQCNNBinaryClassifier(
        input_channel=model_cfg["in_channels"],
        n_qubits=quantum_cfg.get("n_qubits", 4),
        n_layers=quantum_cfg.get("layers", 1),
        backend=quantum_cfg.get("backend", "lightning.qubit"),
        shots=quantum_cfg.get("shots", None),
        use_gpu=quantum_cfg.get("use_gpu", False),
        conv_channels=model_cfg.get("conv_channels", None),
        hidden_sizes=model_cfg.get("hidden_sizes", []),
    )


def run_train_hybrid_qcnn(config):
    return train_kfold(
        config=config,
        model_builder=_build_model,
        model_dir="hybrid_qcnn",
        display_name="Hybrid QCNN",
        flatten=False,
        drop_last=False,
        use_loader_options=True,
        subset_size=None,
        default_binary_classes=(3, 8),
    )
