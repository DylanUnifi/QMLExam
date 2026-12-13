# main.py
# Version: 6.0 – Ajout d'une intégration unifiée avec Weights & Biases (wandb)

import argparse
import numpy as np
import torch
import random
import sys
import wandb
import uuid


from configs.config import load_config
from train_classical_mlp import run_train_classical_mlp
from train_cnn import run_train_cnn
from train_hybrid_qcnn import run_train_hybrid_qcnn
from train_svm import run_train_svm
from train_svm_qkernel import run_train_svm_qkernel
from train_quantum_mlp import run_train_quantum_mlp

try:
    import intel_extension_for_pytorch as ipex
except ImportError:
    # L'importation échoue, mais le code continue de fonctionner sur CPU/CUDA
    print("[INFO] Extension Intel pour PyTorch non trouvée. Le support XPU est désactivé.")
    ipex = None

def set_seed(seed):
    # 1. Setting seeds for standard libraries (Python, NumPy)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    
    # 2. Setting seeds for NVIDIA GPUs (CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        
    # 3. Setting seeds for Intel GPUs (XPU)
    # Nous vérifions si l'attribut 'xpu' existe et si un XPU est disponible
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        try:
            # torch.xpu.manual_seed_all() est la méthode spécifique pour XPU
            torch.xpu.manual_seed_all(seed)
        except AttributeError:
            # Fallback si la méthode spécifique n'est pas encore implémentée ou disponible
            print("[Warning] La fonction torch.xpu.manual_seed_all() n'est pas disponible. Reproductibilité XPU limitée.")
            torch.manual_seed(seed) # Utiliser la méthode CPU/standard comme fallback




def main():
    parser = argparse.ArgumentParser(description="Unified training script for classical, CNN, hybrid QCNN, Quantum MLP,"
                                                 "hybrid_qcnn_svm, SVM, and  models.")
    parser.add_argument("--model", type=str, required=True,
                        help="Model name: classical_mlp, cnn, svm, quantum_mlp, qcnn, svm_qkernel")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to configuration YAML file (default: configs/<model>.yaml)")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset name for unified configs (fashion_mnist, kmnist, cifar10, svhn)")
    parser.add_argument("--optimize", action="store_true",
                        help="Enable Optuna hyperparameter optimization (if supported by the model)")
    parser.add_argument("--project", type=str, default="qml_project",
                        help="Weights & Biases project name")
    parser.add_argument("--resume", action="store_true",
                        help="Resume training from the latest saved checkpoint directory")

    args = parser.parse_args()
    available_models = {"classical_mlp", "cnn", "svm", "quantum_mlp", "hybrid_qcnn", "svm_qkernel"}

    if args.model not in available_models:
        print(f"[ERROR] Unsupported model '{args.model}'. Choose from: {', '.join(available_models)}.")
        sys.exit(1)

    config_path = args.config or f"configs/{args.model}.yaml"
    print(f"[INFO] Loading config: {config_path}" + (f" (dataset={args.dataset})" if args.dataset else ""))
    config = load_config(config_path, dataset=args.dataset)
    set_seed(config.get("seed", 42))

    print(f"[INFO] Starting training for model: {args.model.upper()}")
    print(f"[INFO] Hyperparameter optimization: {'ENABLED' if args.optimize else 'DISABLED'}")
    print(f"[INFO] Resume from checkpoint: {'ENABLED' if args.resume else 'DISABLED'}")

    config.setdefault("training", {})
    config["training"]["resume"] = args.resume

    dataset_name = config["dataset"]["name"]
    base_exp_name = config.get("experiment_name", "default_exp")
    EXPERIMENT_NAME = f"{dataset_name}_{base_exp_name}"

    with wandb.init(
        project=args.project,
        name=f"{args.model}_{uuid.uuid4().hex[:8]}_{EXPERIMENT_NAME}",
        config=config,
        tags=[config["dataset"]["name"], args.model]
    ):
        if args.model == "classical_mlp":
            run_train_classical_mlp(config)
        elif args.model == "cnn":
            run_train_cnn(config)
        elif args.model == "hybrid_qcnn":
            run_train_hybrid_qcnn(config)
        elif args.model == "quantum_mlp":
            run_train_quantum_mlp(config)
        elif args.model == "svm":
            config.setdefault("svm", {})
            config["svm"]["optimize"] = args.optimize
            run_train_svm(config)
        elif args.model == "svm_qkernel":
            run_train_svm_qkernel(config)
        else:
            raise ValueError(f"Unsupported model: {args.model}")

        print(f"[INFO] Training for {args.model.upper()} completed successfully.")


if __name__ == "__main__":
    main()
