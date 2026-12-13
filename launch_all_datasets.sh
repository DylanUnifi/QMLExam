#!/bin/bash

set -euo pipefail

# Script : launch_all_datasets.sh
# Objectif : lancer l'entraînement sur Fashion-MNIST, KMNIST, CIFAR-10 et SVHN
# via train_all.sh <dataset>, chacun dans une session tmux séparée si disponible.
# GPU configurables via GPU_FASHION, GPU_KMNIST, GPU_CIFAR10 et GPU_SVHN (défaut : 0).

GPU_FASHION=${GPU_FASHION:-0}
GPU_KMNIST=${GPU_KMNIST:-0}
GPU_CIFAR10=${GPU_CIFAR10:-0}
GPU_SVHN=${GPU_SVHN:-0}
CONDA_ENV=${CONDA_ENV:-}

CONDA_ACTIVATE_PREFIX=""
if [[ -n "${CONDA_ENV}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    # shellcheck disable=SC2046
    CONDA_BASE=$(conda info --base)
    CONDA_ACTIVATE_PREFIX="source \"${CONDA_BASE}/etc/profile.d/conda.sh\" && conda activate ${CONDA_ENV} &&"
  else
    echo "[WARN] CONDA_ENV est défini mais 'conda' est introuvable dans le PATH. Le lancement continuera sans activation."
  fi
fi

if command -v tmux >/dev/null 2>&1; then
  echo "Lancement Fashion-MNIST (session 'fashion', GPU ${GPU_FASHION})..."
  tmux new-session -d -s fashion "${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_FASHION} bash train_all.sh fashion_mnist"

  echo "Lancement KMNIST (session 'kmnist', GPU ${GPU_KMNIST})..."
  tmux new-session -d -s kmnist "${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_KMNIST} bash train_all.sh kmnist"

  echo "Lancement CIFAR-10 (session 'cifar10', GPU ${GPU_CIFAR10})..."
  tmux new-session -d -s cifar10 "${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_CIFAR10} bash train_all.sh cifar10"

  echo "Lancement SVHN (session 'svhn', GPU ${GPU_SVHN})..."
  tmux new-session -d -s svhn "${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_SVHN} bash train_all.sh svhn"

  echo "Tous les entraînements sont lancés. Utilisez 'tmux attach -t <session>' pour suivre une session."
else
  echo "[WARN] tmux introuvable. Exécution séquentielle."
  eval ${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_FASHION} bash train_all.sh fashion_mnist
  eval ${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_KMNIST} bash train_all.sh kmnist
  eval ${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_CIFAR10} bash train_all.sh cifar10
  eval ${CONDA_ACTIVATE_PREFIX} CUDA_VISIBLE_DEVICES=${GPU_SVHN} bash train_all.sh svhn
fi
