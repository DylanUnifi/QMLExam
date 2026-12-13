import os
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
from joblib import Parallel, delayed
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.svm import SVC
from tqdm.auto import tqdm
import torch
from torch.utils.data import Subset, DataLoader

from data_loader.utils import load_dataset_by_name
from utils.logger import init_logger, write_log
from utils.metrics import log_metrics
import wandb


def _embed_and_entangle(x, wires, n_layers, rotation, theta_val):
    qml.AngleEmbedding(x, wires=wires, rotation=rotation)
    for _ in range(n_layers):
        for i, w in enumerate(wires):
            qml.CZ(wires=[w, wires[(i + 1) % len(wires)]])
        for w in wires:
            qml.RY(theta_val, wires=w)
        qml.AngleEmbedding(x, wires=wires, rotation=rotation)


def build_state_fn(n_wires: int, n_layers: int, rotation: str = "Y", device_name: str = "default.qubit", theta: float = 0.0):
    """Build a PennyLane QNode returning the normalized state vector |psi(x)>."""
    wires = list(range(n_wires))
    dev = qml.device(device_name, wires=n_wires)
    theta_val = float(theta)

    @qml.qnode(dev)
    def state_qnode(x):
        _embed_and_entangle(x, wires, n_layers, rotation, theta_val)
        return qml.state()

    return state_qnode


def compute_statevectors(X, state_fn, desc: str = ""):
    iterator = X
    if desc:
        iterator = tqdm(X, desc=desc)
    states = [np.asarray(state_fn(x), dtype=np.complex128) for x in iterator]
    return np.vstack(states)


def compute_kernel_matrix(X_left, X_right, state_fn, desc: str = ""):
    """Compute fidelity kernel matrix K_ij = |<psi(x_i)|psi(x_j)>|^2 via state vectors."""
    same = X_left is X_right
    S_left = compute_statevectors(X_left, state_fn, desc=desc)
    S_right = S_left if same else compute_statevectors(X_right, state_fn, desc=f"{desc} (ref)" if desc else "")
    overlaps = S_left @ S_right.conj().T
    K = np.abs(overlaps) ** 2
    if same:
        K = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)
    return K


def _center_matrix(M):
    row_mean = M.mean(axis=1, keepdims=True)
    col_mean = M.mean(axis=0, keepdims=True)
    return M - row_mean - col_mean + M.mean()


def centered_kernel_alignment(K, y):
    """Centered Kernel Alignment (CKA) between kernel matrix K and binary labels y."""
    y_norm = np.where(np.asarray(y) == 1, 1.0, -1.0)
    Y = np.outer(y_norm, y_norm)
    K_c = _center_matrix(K)
    Y_c = _center_matrix(Y)
    denom = np.linalg.norm(K_c, "fro") * np.linalg.norm(Y_c, "fro")
    if denom <= 0.0:
        return 0.0
    return float(np.sum(K_c * Y_c) / denom)


def optimize_theta_alignment(X_train, y_train, state_builder, n_grid: int = 41, max_samples: int = 100, seed: int = 42):
    """Grid-search a single scalar theta in [-pi, pi] maximizing CKA on train samples only."""
    rng = np.random.default_rng(seed)
    n = len(X_train)
    if n > max_samples:
        idx = rng.choice(n, size=max_samples, replace=False)
        X_sub = X_train[idx]
        y_sub = y_train[idx]
    else:
        X_sub = X_train
        y_sub = y_train

    theta_grid = np.linspace(-np.pi, np.pi, n_grid)
    best_theta = 0.0
    best_score = -np.inf

    for theta in tqdm(theta_grid, desc="Grid search theta (CKA)"):
        state_fn = state_builder(theta=float(theta))
        K_sub = compute_kernel_matrix(X_sub, X_sub, state_fn, desc="")
        score = centered_kernel_alignment(K_sub, y_sub)
        if score > best_score:
            best_score = score
            best_theta = float(theta)

    print(f"[Theta grid search] Best theta={best_theta:.4f} rad | CKA={best_score:.4f} (n={len(X_sub)})")
    return best_theta, best_score



def select_device_name(qkernel_cfg, n_wires: int, total_wires: int):
    base_device = qkernel_cfg.get("device", "default.qubit")
    use_gpu = qkernel_cfg.get("use_gpu", False)
    cuda_device = qkernel_cfg.get("cuda_device", "lightning.gpu") # Pour NVIDIA
    
    # Définir le simulateur C++ générique rapide comme prochaine priorité
    lightning_cpu_device = "lightning.qubit"

    if not use_gpu:
        print(f"[Info] GPU non demandé, utilisation du simulateur de base: {base_device}")
        return base_device

    # --- 1. Tenter CUDA (NVIDIA) ---
    if torch.cuda.is_available():
        try:
            # Vérifie si le simulateur GPU PennyLane fonctionne
            qml.device(cuda_device, wires=total_wires)
            print(f"[Info] Utilisation du simulateur GPU CUDA: {cuda_device}")
            return cuda_device
        except Exception as exc:
            print(f"[Warning] Le simulateur CUDA '{cuda_device}' a échoué ({exc}); tentative de fallback...")
    else:
        print("[Warning] GPU demandé, mais CUDA (NVIDIA) non disponible.")

    # --- 2. Tenter XPU (Intel) ---
    # La détection XPU nous fait sauter directement au simulateur CPU C++ rapide
    if hasattr(torch, 'xpu') and torch.xpu.is_available():
        print("[Info] Périphérique XPU Intel détecté. Tentative de simulateur CPU C++ rapide.")
        
    # --- 3. Tenter lightning.qubit (Simulateur C++ rapide générique) ---
    try:
        # Tente le simulateur C++ rapide et stable
        qml.device(lightning_cpu_device, wires=total_wires)
        print(f"[Info] Utilisation du simulateur CPU C++ rapide: {lightning_cpu_device}")
        return lightning_cpu_device
    except Exception as exc:
        print(f"[Warning] Le simulateur {lightning_cpu_device} a échoué ({exc}); fallback vers {base_device}.")
        
    # --- 4. Fallback Final (default.qubit) ---
    return base_device


def _compute_kernel_row(x_row, X_ref, kernel_fn):
    return [kernel_fn(x_row, x_ref) for x_ref in X_ref]


def compute_kernel_matrix_with_progress(X_left, X_right, kernel_fn, workers: int = 1, desc: str = ""):
    workers = max(1, int(workers or 1))
    iterator = range(len(X_left))
    if desc:
        iterator = tqdm(iterator, desc=desc)

    if workers == 1:
        rows = [_compute_kernel_row(X_left[i], X_right, kernel_fn) for i in iterator]
    else:
        try:
            rows = Parallel(n_jobs=workers, prefer="processes", backend="loky")(
                delayed(_compute_kernel_row)(X_left[i], X_right, kernel_fn) for i in iterator
            )
        except Exception as exc:
            print(f"[Warning] Parallel kernel computation failed ({exc}); falling back to single-worker mode.")
            rows = [_compute_kernel_row(X_left[i], X_right, kernel_fn) for i in tqdm(range(len(X_left)), desc=f"{desc} (fallback)")]

    return np.array(rows)


def prepare_features(dataset, batch_size):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    X_parts, y_parts = [], []
    for xb, yb in loader:
        X_parts.append(xb.view(xb.size(0), -1))
        y_parts.append(yb)
    X = torch.cat(X_parts, dim=0)
    y = torch.cat(y_parts, dim=0)
    return X.numpy(), y.numpy()


def run_train_svm_qkernel(config):
    dataset_cfg = config.get("dataset", {})
    dataset_name = dataset_cfg.get("name")
    base_exp_name = config.get("experiment_name", "default_exp")
    experiment_name = f"{dataset_name}_{base_exp_name}_qkernel"

    checkpoint_cfg = config.get("checkpoint", {})
    checkpoint_root = checkpoint_cfg.get("save_dir", os.path.join("engine", "checkpoints"))
    checkpoint_subdir = checkpoint_cfg.get("subdir", os.path.join("svm_qkernel", experiment_name))

    save_dir = os.path.join(checkpoint_root, checkpoint_subdir)
    log_dir = os.path.join(save_dir, "logs")
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    wandb.init(project="qml_project", name=experiment_name, config=config)

    training_cfg = config.get("training", {})
    batch_size = training_cfg.get("batch_size", 128)

    binary_classes = dataset_cfg.get("binary_classes", config.get("binary_classes", [3, 8]))
    grayscale = dataset_cfg.get("grayscale", config.get("model", {}).get("grayscale"))

    qkernel_cfg = config.get("qkernel", {})
    n_wires = qkernel_cfg.get("n_wires", 6)
    n_layers = qkernel_cfg.get("n_layers", 2)
    rotation = qkernel_cfg.get("rotation", "Y")
    total_wires = n_wires
    # 1. D'abord, on sélectionne le device (cette fonction gère déjà le fallback CPU si pas de GPU)
    device_name = select_device_name(qkernel_cfg, n_wires, total_wires)

    use_pca = qkernel_cfg.get("use_pca", True)
    pca_components = qkernel_cfg.get("pca_components", n_wires)
    max_samples = qkernel_cfg.get("max_samples", 1500)
    C = qkernel_cfg.get("C", 1.0)
    trainable_kernel = bool(qkernel_cfg.get("trainable_kernel", False))
    angle_scale = float(qkernel_cfg.get("angle_scale", 1.5708))

    # --- MODIFICATION ROBUSTE : Vérifier le device RÉELLEMENT utilisé ---
    
    # On regarde si le nom du device final contient "gpu" (ex: "lightning.gpu")
    is_running_on_gpu = "gpu" in device_name.lower()

    if is_running_on_gpu:
        # CAS 1 : On est vraiment sur GPU -> Pas de multiprocessing (trop de contention/overhead)
        kernel_workers = 1
        print(f"[INFO] Backend GPU actif ({device_name}) : 'kernel_workers' forcé à 1 pour la performance.")
    else:
        # CAS 2 : On est sur CPU (soit par choix, soit par fallback) -> Multiprocessing activé
        requested_workers = qkernel_cfg.get("kernel_workers")
        kernel_workers = requested_workers or os.cpu_count() or 1
        print(f"[INFO] Backend CPU actif ({device_name}) : Utilisation de {kernel_workers} workers.")
    
    # -------------------------------------------------------------------

    log_path, log_file = init_logger(log_dir, "svm_qkernel")
    # ... (suite du code)

    write_log(
        log_file,
        f"[QKernel SVM] Dataset: {dataset_name}, wires: {n_wires}, layers: {n_layers}, PCA: {use_pca} ({pca_components}), device: {device_name}, use_gpu: {qkernel_cfg.get('use_gpu', False)}, kernel_workers: {kernel_workers}\n",
    )

    train_dataset, test_dataset = load_dataset_by_name(
        name=dataset_name,
        batch_size=batch_size,
        binary_classes=binary_classes,
        grayscale=grayscale,
    )

    full_train_dataset = train_dataset
    # --- CRITICAL FIX FOR QUANTUM SVM ---
    # Use a very small subset because QSVM is O(N^2)
    subset_size = 500  # <--- KEEP THIS SMALL (100-300 max)
    indices = torch.randperm(len(full_train_dataset))[:subset_size]
    train_dataset = torch.utils.data.Subset(full_train_dataset, indices)

    print(f"QSVM Subset created: {len(train_dataset)} samples.")
    # ------------------------------------

    X_raw, y_raw = prepare_features(train_dataset, batch_size=batch_size)

    scaler = StandardScaler()
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(X_raw, y_raw, test_size=0.2, random_state=42)
    scaler.fit(X_train_raw)

    from sklearn.decomposition import PCA

    pca = None
    if use_pca:
        pca = PCA(n_components=min(pca_components, n_wires))
        pca.fit(scaler.transform(X_train_raw))

    def _base_transform(X):
        X_proc = scaler.transform(X)
        if pca is not None:
            X_proc = pca.transform(X_proc)
        else:
            X_proc = X_proc[:, :n_wires]
        if X_proc.shape[1] != n_wires:
            if X_proc.shape[1] < n_wires:
                pad_width = n_wires - X_proc.shape[1]
                X_proc = np.pad(X_proc, ((0, 0), (0, pad_width)), mode="constant")
            else:
                X_proc = X_proc[:, :n_wires]
        return X_proc

    X_train_base = _base_transform(X_train_raw)
    angle_scaler = MinMaxScaler(feature_range=(0.0, angle_scale), clip=True)
    angle_scaler.fit(X_train_base)

    def transform_features(X):
        return angle_scaler.transform(_base_transform(X))

    X_train_proc = angle_scaler.transform(X_train_base)
    X_val_proc = transform_features(X_val_raw)

    def state_builder(theta: float):
        return build_state_fn(
            n_wires=n_wires,
            n_layers=n_layers,
            rotation=rotation,
            device_name=device_name,
            theta=theta,
        )

    if trainable_kernel:
        theta, best_cka = optimize_theta_alignment(
            X_train_proc, y_train, state_builder, n_grid=41, max_samples=100, seed=config.get("seed", 42)
        )
        write_log(log_file, f"Trainable kernel enabled: selected theta={theta:.6f} (CKA={best_cka:.4f})\n")
    else:
        theta = 0.0
        best_cka = None
        write_log(log_file, "Trainable kernel disabled: theta=0.0\n")

    state_fn = state_builder(theta=theta)

    write_log(log_file, "Building training kernel matrix via state vectors...\n")
    t_start = time.time()
    K_train = compute_kernel_matrix(X_train_proc, X_train_proc, state_fn, desc="Train statevectors")
    write_log(log_file, f"Finished training kernel matrix in {time.time() - t_start:.2f}s\n")

    write_log(log_file, "Building validation kernel matrix via state vectors...\n")
    K_val = compute_kernel_matrix(X_val_proc, X_train_proc, state_fn, desc="Val statevectors")

    svm_model = SVC(kernel="precomputed", C=C, probability=True)
    svm_model.fit(K_train, y_train)

    metrics = log_metrics(y_val, svm_model.predict(K_val))
    try:
        y_val_proba = svm_model.predict_proba(K_val)[:, 1]
        roc_auc_val = roc_auc_score(y_val, y_val_proba)
    except Exception as exc:  # pragma: no cover - robustness for edge cases
        print(f"[Warning] Could not compute ROC AUC on val set: {exc}")
        roc_auc_val = float("nan")

    bal_acc_val = balanced_accuracy_score(y_val, svm_model.predict(K_val))

    write_log(log_file, f"Validation Metrics: acc={metrics[0]:.4f}, f1={metrics[1]:.4f}, precision={metrics[2]:.4f}, recall={metrics[3]:.4f}, Balanced Acc={bal_acc_val:.4f}, ROC AUC={roc_auc_val:.4f}\n")
    wandb.log({
        "val/accuracy": metrics[0],
        "val/f1": metrics[1],
        "val/precision": metrics[2],
        "val/recall": metrics[3],
        "val/balanced_accuracy": bal_acc_val,
        "val/auc": roc_auc_val,
    })

    cm = confusion_matrix(y_val, svm_model.predict(K_val))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    cm_path = os.path.join(save_dir, "confusion_matrix_val.png")
    disp.plot()
    plt.savefig(cm_path)
    plt.close()
    wandb.log({"confusion_matrix_val": wandb.Image(cm_path)})

    if test_dataset is not None:
        X_test_raw, y_test = prepare_features(test_dataset, batch_size=batch_size)
        X_test_proc = transform_features(X_test_raw)
        write_log(log_file, "Building test kernel matrix via state vectors...\n")
        K_test = compute_kernel_matrix(X_test_proc, X_train_proc, state_fn, desc="Test statevectors")

        y_pred_test = svm_model.predict(K_test)
        acc_test, f1_test, precision_test, recall_test = log_metrics(y_test, y_pred_test)

        try:
            y_test_proba = svm_model.predict_proba(K_test)[:, 1]
            roc_auc_test = roc_auc_score(y_test, y_test_proba)
        except Exception as exc:  # pragma: no cover - robustness for edge cases
            print(f"[Warning] Could not compute ROC AUC on test set: {exc}")
            roc_auc_test = float("nan")

        bal_acc_test = balanced_accuracy_score(y_test, y_pred_test)

        write_log(log_file, f"Test Metrics: acc={acc_test:.4f}, f1={f1_test:.4f}, precision={precision_test:.4f}, recall={recall_test:.4f}, Balanced Acc={bal_acc_test:.4f}, ROC AUC={roc_auc_test:.4f}\n")
        wandb.log({
            "test/accuracy": acc_test,
            "test/f1": f1_test,
            "test/precision": precision_test,
            "test/recall": recall_test,
            "test/balanced_accuracy": bal_acc_test,
            "test/auc": roc_auc_test,
        })

        cm_test = confusion_matrix(y_test, y_pred_test)
        disp_test = ConfusionMatrixDisplay(confusion_matrix=cm_test)
        cm_test_path = os.path.join(save_dir, "confusion_matrix_test.png")
        disp_test.plot()
        plt.savefig(cm_test_path)
        plt.close()
        wandb.log({"confusion_matrix_test": wandb.Image(cm_test_path)})

    model_payload = {
        "svc": svm_model,
        "scaler": scaler,
        "pca": pca,
        "angle_scaler": angle_scaler,
        "train_features": X_train_proc,
        "kernel_params": {
            "n_wires": n_wires,
            "n_layers": n_layers,
            "rotation": rotation,
            "device_name": device_name,
            "C": C,
            "theta": float(theta),
            "trainable_kernel": trainable_kernel,
            "angle_scale": angle_scale,
        },
    }
    joblib.dump(model_payload, os.path.join(save_dir, "svm_qkernel_model.pkl"))

    log_file.close()
    print("Quantum kernel SVM training complete.")
    wandb.finish()


if __name__ == "__main__":
    import yaml
    with open("configs/config_train_svm_qkernel_fashion.yaml", "r") as f:
        config = yaml.safe_load(f)
    run_train_svm_qkernel(config)
