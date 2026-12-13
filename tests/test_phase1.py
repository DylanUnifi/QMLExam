import os
import sys
import tempfile
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.optim as optim

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from utils.checkpoint import save_checkpoint, load_checkpoint, resolve_run_dir
from utils.scheduler import get_scheduler
from train_svm_qkernel import (
    build_state_fn,
    compute_kernel_matrix,
    centered_kernel_alignment,
    optimize_theta_alignment,
)


def old_swap_test_kernel(n_wires, n_layers, rotation="Y", theta=0.0):
    register_a = list(range(n_wires))
    register_b = list(range(n_wires, 2 * n_wires))
    ancilla = 2 * n_wires
    dev = qml.device("default.qubit", wires=2 * n_wires + 1)

    def _embed(x, wires, th):
        qml.AngleEmbedding(x, wires=wires, rotation=rotation)
        for _ in range(n_layers):
            for i, w in enumerate(wires):
                qml.CZ(wires=[w, wires[(i + 1) % len(wires)]])
            for w in wires:
                qml.RY(th, wires=w)
            qml.AngleEmbedding(x, wires=wires, rotation=rotation)

    @qml.qnode(dev)
    def qnode(x, y):
        _embed(x, register_a, theta)
        _embed(y, register_b, theta)
        qml.Hadamard(wires=ancilla)
        for i in range(n_wires):
            qml.CSWAP(wires=[ancilla, register_a[i], register_b[i]])
        qml.Hadamard(wires=ancilla)
        return qml.expval(qml.Projector([0], wires=ancilla))

    def kfn(x, y):
        return float(2 * qnode(x, y) - 1)

    return kfn


def test_checkpoints():
    print("\n--- Test 1: Checkpoints & Resume ---")
    with tempfile.TemporaryDirectory() as tmp:
        run1 = resolve_run_dir(tmp, resume=False)
        run2 = resolve_run_dir(tmp, resume=False)
        assert run1 != run2, "resume=False must create distinct run directories"

        model = nn.Linear(4, 1)
        opt = optim.Adam(model.parameters(), lr=1e-3)
        folds_dir = os.path.join(run1, "folds")
        orig_w = model.weight.detach().clone()

        ckpt_path = save_checkpoint(model, opt, epoch=2, checkpoint_dir=folds_dir, fold=0, best_val_loss=0.3210, best_f1=0.8765)
        assert os.path.basename(ckpt_path) == "fold_0_best_model.pt"
        assert os.path.isfile(ckpt_path)

        with torch.no_grad():
            model.weight.zero_()
        model, opt, start_epoch, best_val_loss = load_checkpoint(model, opt, folds_dir, fold=0)
        assert start_epoch == 3, f"Expected start_epoch=3, got {start_epoch}"
        assert abs(best_val_loss - 0.3210) < 1e-6, f"Expected best_val_loss=0.3210, got {best_val_loss}"
        assert torch.allclose(model.weight, orig_w), "Model weights were not restored!"

        resumed = resolve_run_dir(tmp, resume=True)
        assert resumed == sorted([run1, run2])[-1]

        bad_model = nn.Linear(8, 1)
        try:
            load_checkpoint(bad_model, None, folds_dir, fold=0)
            raise AssertionError("Should have raised RuntimeError for mismatched model")
        except RuntimeError:
            pass
        assert os.path.isfile(ckpt_path), "Checkpoint must NOT be deleted on RuntimeError!"

    print("PASS: Checkpoints, resume, best_val_loss restoration, and non-deletion verified.")


def test_scheduler():
    print("\n--- Test 2: Scheduler ---")
    model = nn.Linear(4, 1)
    opt = optim.Adam(model.parameters(), lr=1e-3)

    assert get_scheduler(opt, "none") is None
    assert get_scheduler(opt, None) is None

    step_sched = get_scheduler(opt, "StepLR", {"step_size": 3, "gamma": 0.25})
    assert isinstance(step_sched, optim.lr_scheduler.StepLR)
    assert step_sched.step_size == 3 and step_sched.gamma == 0.25

    plat_sched = get_scheduler(opt, "plateau", {"factor": 0.5, "patience": 2, "min_lr": 1e-6})
    assert isinstance(plat_sched, optim.lr_scheduler.ReduceLROnPlateau)
    assert plat_sched.mode == "min", f"Expected plateau mode='min', got {plat_sched.mode}"

    lrs = []
    for _ in range(5):
        plat_sched.step(0.5)
        lrs.append(opt.param_groups[0]["lr"])
    print("  Plateau LRs across 5 flat epochs (patience=2, factor=0.5):", lrs)
    assert lrs[-1] < 1e-3 and np.isclose(lrs[-1], 5e-4), f"Expected LR to drop to 5e-4, got {lrs[-1]}"

    try:
        get_scheduler(opt, "unknown_sched")
        raise AssertionError("Should have raised ValueError for unknown scheduler")
    except ValueError as e:
        print("  Unknown scheduler error:", e)

    print("PASS: Scheduler none, steplr, plateau LR decay, and unknown error verified.")


def test_quantum_kernel():
    print("\n--- Test 3: Quantum Kernel (state vectors vs swap test, symmetry, diagonal, CKA grid) ---")
    rng = np.random.default_rng(42)
    n_wires = 4
    n_layers = 2
    X_small = rng.uniform(-1.0, 1.0, size=(4, n_wires))

    state_fn_0 = build_state_fn(n_wires=n_wires, n_layers=n_layers, rotation="Y", device_name="default.qubit", theta=0.0)
    K_sv = compute_kernel_matrix(X_small, X_small, state_fn_0)

    swap_fn_0 = old_swap_test_kernel(n_wires=n_wires, n_layers=n_layers, rotation="Y", theta=0.0)
    K_swap = np.array([[swap_fn_0(X_small[i], X_small[j]) for j in range(len(X_small))] for i in range(len(X_small))])

    max_diff = float(np.max(np.abs(K_sv - K_swap)))
    print(f"  Max |K_statevector - K_swaptest| at theta=0: {max_diff:.3e}")
    assert max_diff < 1e-6, f"Mismatch between state vector kernel and swap test: {max_diff}"
    assert np.allclose(K_sv, K_sv.T, atol=1e-12), "Kernel matrix is not symmetric!"
    assert np.allclose(np.diag(K_sv), 1.0, atol=1e-12), "Kernel diagonal is not 1!"

    X_grid = rng.uniform(-1.0, 1.0, size=(20, n_wires))
    y_grid = np.array([0] * 10 + [1] * 10)
    cka_0 = centered_kernel_alignment(compute_kernel_matrix(X_grid, X_grid, state_fn_0), y_grid)
    best_theta, best_cka = optimize_theta_alignment(
        X_grid,
        y_grid,
        lambda theta: build_state_fn(n_wires=n_wires, n_layers=n_layers, rotation="Y", device_name="default.qubit", theta=theta),
        n_grid=41,
        max_samples=100,
    )
    assert -np.pi <= best_theta <= np.pi
    assert best_cka >= cka_0 - 1e-12, f"Grid search CKA ({best_cka}) should be >= CKA(0) ({cka_0})"
    print(f"  CKA(theta=0)={cka_0:.4f} | best_theta={best_theta:.4f} | best_CKA={best_cka:.4f}")
    print("PASS: State-vector kernel matches swap test, symmetric, unit diagonal, and CKA grid search works.")


if __name__ == "__main__":
    test_checkpoints()
    test_scheduler()
    test_quantum_kernel()
    print("\nALL PHASE 1 TESTS PASSED!")
