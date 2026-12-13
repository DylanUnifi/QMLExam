"""Select the hardest binary class pair in KMNIST using 3-fold CV.

Evaluates all 45 class pairs on the KMNIST *train* split only (never test),
using a scikit-learn Pipeline with PCA(n_components=6) followed by
LogisticRegression so that PCA is fit strictly inside each CV fold.
"""

from itertools import combinations
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from torchvision import datasets


KMNIST_CLASSES = {
    0: "o (お)",
    1: "ki (き)",
    2: "su (す)",
    3: "tsu (つ)",
    4: "na (な)",
    5: "ha (は)",
    6: "ma (ま)",
    7: "ya (や)",
    8: "re (れ)",
    9: "wo (を)",
}


def main():
    # Load ONLY the training split; never touch the test split.
    train_set = datasets.KMNIST(root="./data", train=True, download=True)

    # Flatten and apply the same normalization as data_loader/utils.py:
    # ToTensor() -> [0, 1], Normalize(mean=[0.5], std=[0.5]) -> [-1, 1]
    X_all = train_set.data.numpy().astype(np.float32) / 255.0
    X_all = (X_all - 0.5) / 0.5
    X_all = X_all.reshape(len(X_all), -1)
    y_all = train_set.targets.numpy()

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    results = []

    for c0, c1 in combinations(range(10), 2):
        mask = (y_all == c0) | (y_all == c1)
        X_pair = X_all[mask]
        y_pair = (y_all[mask] == c1).astype(np.int64)

        pipe = Pipeline([
            ("pca", PCA(n_components=6, random_state=42)),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ])

        scores = cross_val_score(pipe, X_pair, y_pair, cv=cv, scoring="accuracy")
        results.append((scores.mean(), scores.std(), c0, c1))

    # Hardest pairs = lowest cross-validated accuracy
    results.sort(key=lambda item: item[0])

    print("Top 5 hardest KMNIST class pairs (PCA=6 + LogisticRegression, 3-fold CV, train split only):")
    for rank, (mean_acc, std_acc, c0, c1) in enumerate(results[:5], start=1):
        print(
            f"  {rank}. [{c0}, {c1}] ({KMNIST_CLASSES[c0]} vs {KMNIST_CLASSES[c1]}) "
            f"- accuracy: {mean_acc:.4f} +/- {std_acc:.4f}"
        )

    best_mean, best_std, best_c0, best_c1 = results[0]
    print(
        f"\nSelected pair: [{best_c0}, {best_c1}] "
        f"({KMNIST_CLASSES[best_c0]} vs {KMNIST_CLASSES[best_c1]}) "
        f"- CV accuracy: {best_mean:.4f} +/- {best_std:.4f}"
    )


if __name__ == "__main__":
    main()
