import copy
import os
import yaml

FIELD_RULES = {
    "training": {
        "epochs": lambda x: isinstance(x, int) and x >= 1,
        "batch_size": lambda x: isinstance(x, int) and x > 0,
        "learning_rate": lambda x: isinstance(x, float) and 0 < x <= 1,
        "kfold": lambda x: isinstance(x, int) and x >= 2,
        "early_stopping": lambda x: isinstance(x, int) and x >= 0,
    },
    "model": {
        "input_size": lambda x: isinstance(x, int) and x > 0,
    },
    "dataset": {
        "name": lambda x: isinstance(x, str),
        "binary_classes": lambda x: isinstance(x, list) and all(isinstance(c, int) for c in x),
        "in_channels": lambda x: isinstance(x, int) and x > 0,
    },
    "checkpoint": {
        "save_dir": lambda x: isinstance(x, str),
        "subdir": lambda x: isinstance(x, str),
    },
}

DATASET_ALIASES = {
    "fashion": "fashion_mnist",
    "fashion-mnist": "fashion_mnist",
    "fashion_mnist": "fashion_mnist",
    "kmnist": "kmnist",
    "cifar10": "cifar10",
    "cifar-10": "cifar10",
    "svhn": "svhn",
}


def deep_merge(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def normalize_dataset_name(name):
    key = name.strip().lower()
    return DATASET_ALIASES.get(key, key)


def load_config(path="config.yaml", dataset=None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Fichier de configuration introuvable : {path}")

    try:
        with open(path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ValueError(f"Erreur de parsing YAML dans '{path}': {e}")

    if not isinstance(config, dict):
        raise ValueError("Le fichier YAML doit contenir un dictionnaire en racine.")

    if "datasets" in config:
        datasets_map = config["datasets"]
        if not isinstance(datasets_map, dict) or not datasets_map:
            raise ValueError(f"La section 'datasets' dans '{path}' doit être un dictionnaire non vide.")

        if dataset is None:
            raise ValueError(
                f"La config '{path}' contient des surcharges par dataset. "
                f"Spécifiez --dataset parmi : {list(datasets_map.keys())}"
            )

        ds_key = normalize_dataset_name(dataset)
        if ds_key not in datasets_map:
            raise ValueError(
                f"Dataset '{dataset}' inconnu dans '{path}'. "
                f"Disponibles : {list(datasets_map.keys())}"
            )

        base_cfg = {k: v for k, v in config.items() if k != "datasets"}
        resolved = deep_merge(base_cfg, datasets_map[ds_key] or {})
        resolved.setdefault("dataset", {})["name"] = ds_key

        base_exp = resolved.get("experiment_name", "default_exp")
        resolved["experiment_name"] = base_exp
        ckpt = resolved.setdefault("checkpoint", {})
        ckpt.setdefault("save_dir", "checkpoints")
        ckpt.setdefault("subdir", f"{ds_key}_{os.path.splitext(os.path.basename(path))[0]}")
        return resolved

    if dataset is not None:
        config = copy.deepcopy(config)
        config.setdefault("dataset", {})["name"] = normalize_dataset_name(dataset)

    return config
