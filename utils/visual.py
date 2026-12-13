# utils/visual.py
# Version: 3.0

import os
import matplotlib.pyplot as plt


def save_plots(fold, loss_history, f1_history, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    plt.figure()
    plt.plot(loss_history, label='Train Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title(f'Train Loss - Fold {fold}')
    plt.savefig(os.path.join(save_dir, f'loss_fold_{fold}.png'))
    plt.close()

    plt.figure()
    plt.plot(f1_history, label='Val F1 Score')
    plt.xlabel('Epoch')
    plt.ylabel('F1 Score')
    plt.legend()
    plt.title(f'Validation F1 Score - Fold {fold}')
    plt.savefig(os.path.join(save_dir, f'f1_fold_{fold}.png'))
    plt.close()
