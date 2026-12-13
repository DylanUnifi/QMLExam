#!/bin/bash

set -euo pipefail

# Script : train_all_kmnist.sh
# But : entraîner tous les modèles pertinents sur KMNIST avec main.py
# et enregistrer les logs dans le dossier logs_kmnist/

mkdir -p logs_kmnist

echo "=============================="
echo "Training Classical MLP..."
echo "=============================="
python main.py --model classical_mlp --config configs/config_train_classical_mlp_kmnist.yaml | tee logs_kmnist/classical_mlp.log

echo "=============================="
echo "Training CNN..."
echo "=============================="
python main.py --model cnn --config configs/config_train_cnn_kmnist.yaml | tee logs_kmnist/cnn.log

echo "=============================="
echo "Training Quantum MLP..."
echo "=============================="
python main.py --model quantum_mlp --config configs/config_train_quantum_mlp_kmnist.yaml | tee logs_kmnist/quantum_mlp.log

echo "=============================="
echo "Training Hybrid QCNN..."
echo "=============================="
python main.py --model hybrid_qcnn --config configs/config_train_hybrid_qcnn_kmnist.yaml | tee logs_kmnist/hybrid_qcnn.log

echo "=============================="
echo "Training Classical SVM..."
echo "=============================="
python main.py --model svm --config configs/config_train_svm_kmnist.yaml --optimize | tee logs_kmnist/svm.log

echo "=============================="
echo "Training Quantum Kernel SVM..."
echo "=============================="
python main.py --model svm_qkernel --config configs/config_train_svm_qkernel_kmnist.yaml | tee logs_kmnist/svm_qkernel.log

echo "=============================="
echo "All trainings on KMNIST finished!"
