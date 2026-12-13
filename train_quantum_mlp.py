# train_quantum_mlp.py

from models.hybrid_qclassical import QuantumResidualMLP
from trainer import train_kfold


def _build_model(config, input_size):
    model_cfg = config.get("model", {})
    quantum_cfg = config.get("quantum", {})
    return QuantumResidualMLP(
        input_size=input_size,
        hidden_sizes=model_cfg.get("hidden_sizes", None),
        n_qubits=quantum_cfg.get("n_qubits", 4),
        n_layers=quantum_cfg.get("layers", 2),
        backend=quantum_cfg.get("backend", "lightning.qubit"),
        shots=quantum_cfg.get("shots", None),
        use_gpu=quantum_cfg.get("use_gpu", False),
    )


def run_train_quantum_mlp(config):
    return train_kfold(
        config=config,
        model_builder=_build_model,
        model_dir="quantum_mlp",
        display_name="Quantum MLP",
        flatten=True,
        drop_last=True,
        use_loader_options=True,
        subset_size=500,
        default_binary_classes=(0, 1),
    )
