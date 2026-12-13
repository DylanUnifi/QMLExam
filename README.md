# Binary Image Classification With Classical & Quantum Machine Learning:

This repository compares classical and quantum approaches for **binary image classification (classes 3 vs 8 on Fashion-MNIST/SVHN/CIFAR-10, and classes 1 vs 2 on KMNIST)** across Fashion-MNIST, KMNIST, SVHN, and CIFAR-10. Models include classical MLPs and CNNs, hybrid quantum CNNs, quantum residual MLPs, and SVM baselines (standard and quantum-kernel variants). The goal is to study performance, trainability, and optimization challenges highlighted in *Challenges and Opportunities in Quantum Machine Learning* (Cerezo et al., 2023).

## Datasets

- **Fashion-MNIST**: 28×28 grayscale (Dress vs Bag)
- **KMNIST (Kuzushiji-MNIST)**: 28×28 grayscale (classes 1 vs 2: *ki* `き` vs *su* `す`, selected as the hardest pair on the train split via `scripts/select_kmnist_pair.py`)
- **SVHN**: 32×32 RGB (Digits 3 vs 8)
- **CIFAR-10**: 32×32 RGB (Cat vs Ship)

## Models

- **Classical MLP / CNN**: configurable channel and hidden-layer depths, residual blocks, dropout.
- **Hybrid QCNN**: convolutional stem feeding a PennyLane quantum layer with configurable qubits, layers.
- **Quantum Residual MLP**: classical embedding stack followed by a batch-aware quantum layer using PennyLane TorchLayer.
- **SVM & Quantum-Kernel SVM**: scikit-learn SVC with optional Optuna search plus a precomputed-kernel variant driven by PennyLane state kernels.

## How to Run

Clone and set up the environment:

``` bash
git clone https://github.com/DylanUnifi/QuantumMLExam.git
cd QuantumMLExam
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Docker / Docker Compose

Build and run the project without installing dependencies locally. CPU-only image:

``` bash
docker build -t quantum-ml-exam .
docker run --rm -it quantum-ml-exam
```

Use Docker Compose for repeatable runs and persisted outputs:

``` bash
# CPU (default)
docker compose up --build trainer

# GPU (requires NVIDIA Container Toolkit)
docker compose --profile gpu up --build trainer-gpu

# Start an interactive shell (default CMD) with ports forwarded for Jupyter
docker compose run --service-ports trainer

# Launch Jupyter Lab inside the container
docker compose run --service-ports trainer jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```

**Main Script**

Use `main.py` to launch any model with its config:

``` bash
python3 main.py --model model_name --config configs/model_config.yaml
```

### Direct script invocation

``` bash
python train_model_name.py --config configs/model_config.yaml
```

## Interestings Results (mean over folds)

- **Classical MLP**: Fashion-MNIST F1 ≈ 0.987 / AUC ≈ 0.998; SVHN F1 ≈ 0.800 / AUC ≈ 0.924; CIFAR-10 F1 ≈ 0.798 / AUC ≈ 0.887.
- **Quantum MLP**: Fashion-MNIST F1 ≈ 0.639 (instability on one fold); SVHN F1 ≈ 0.852 (Recall ≈ 0.99, Precision ≈ 0.75); CIFAR-10 F1 ≈ 0.67–0.70 with higher variance.

These results illustrate the stability of classical models and the optimization sensitivity of quantum approaches on harder datasets.

## Outputs

Training logs, TensorBoard traces, checkpoints, confusion matrices, and (for quantum kernels) kernel heatmaps are stored under `outputs/` and `engine/checkpoints/`. GPU usage, backend selection, and data-loader performance settings are all logged for reproducibility.

## Support

Open an issue on GitHub or email [dylan.fouepe\@edu.unifi.it](mailto:dylan.fouepe@edu.unifi.it) for questions or contributions.
