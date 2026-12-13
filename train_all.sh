#!/bin/bash

set -euo pipefail

# Script : train_all.sh <dataset>
# But : entraîner tous les modèles sur un dataset donné avec main.py
# et les configs unifiées configs/<modele>.yaml.
# Usage : bash train_all.sh [fashion_mnist|kmnist|cifar10|svhn]

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <dataset> (fashion_mnist | kmnist | cifar10 | svhn)"
  exit 1
fi

DATASET="$1"
case "${DATASET}" in
  fashion_mnist|kmnist|cifar10|svhn)
    ;;
  *)
    echo "[ERROR] Dataset '${DATASET}' non supporté. Utilisez : fashion_mnist, kmnist, cifar10 ou svhn."
    exit 1
    ;;
esac

LOG_DIR="logs_${DATASET}"
mkdir -p "${LOG_DIR}"

echo "=============================="
echo "Training Classical MLP on ${DATASET}..."
echo "=============================="
python main.py --model classical_mlp --dataset "${DATASET}" --config configs/classical_mlp.yaml | tee "${LOG_DIR}/classical_mlp.log"

echo "=============================="
echo "Training CNN on ${DATASET}..."
echo "=============================="
python main.py --model cnn --dataset "${DATASET}" --config configs/cnn.yaml | tee "${LOG_DIR}/cnn.log"

echo "=============================="
echo "Training Quantum MLP on ${DATASET}..."
echo "=============================="
python main.py --model quantum_mlp --dataset "${DATASET}" --config configs/quantum_mlp.yaml | tee "${LOG_DIR}/quantum_mlp.log"

echo "=============================="
echo "Training Hybrid QCNN on ${DATASET}..."
echo "=============================="
python main.py --model hybrid_qcnn --dataset "${DATASET}" --config configs/hybrid_qcnn.yaml | tee "${LOG_DIR}/hybrid_qcnn.log"

echo "=============================="
echo "Training Classical SVM on ${DATASET}..."
echo "=============================="
python main.py --model svm --dataset "${DATASET}" --config configs/svm.yaml --optimize | tee "${LOG_DIR}/svm.log"

echo "=============================="
echo "Training Quantum Kernel SVM on ${DATASET}..."
echo "=============================="
python main.py --model svm_qkernel --dataset "${DATASET}" --config configs/svm_qkernel.yaml | tee "${LOG_DIR}/svm_qkernel.log"

echo "=============================="
echo "All trainings on ${DATASET} finished!"
