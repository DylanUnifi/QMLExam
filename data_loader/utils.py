# data_loader/utils.py

from torchvision import datasets, transforms
from torch.utils.data import Subset
import torch
from torchvision.datasets import SVHN


def build_transform(grayscale=True, augment=False):
    """Crée une pipeline de transformations standardisée."""
    transform_list = []
    if grayscale:
        transform_list.append(transforms.Grayscale())
    if augment:
        transform_list.extend([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.RandomCrop(28, padding=4),
        ])
    if grayscale:
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=[0.5], std=[0.5]))  # 1 canal
    else:
        transform_list.append(transforms.ToTensor())
        transform_list.append(transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]))  # 3 canaux

    return transforms.Compose(transform_list)


def relabel_subset(subset, targets, binary_classes):
    binary_targets = [1 if targets[i] == binary_classes[1] else 0 for i in subset.indices]
    for idx, label in zip(subset.indices, binary_targets):
        targets[idx] = label
    return subset


def load_dataset_by_name(name, batch_size=64, binary_classes=[3, 8], grayscale=None, root='./data'):
    """
    Charge le dataset spécifié et renvoie train_dataset, test_dataset.
    """
    if grayscale is None:
        grayscale = name.lower() not in {"cifar10", "svhn"}

    if name.lower() in {'fashion_mnist', 'kmnist'}:
        transform = build_transform(grayscale=grayscale, augment=False)
        dataset_cls = datasets.FashionMNIST if name.lower() == 'fashion_mnist' else datasets.KMNIST
        train_set = dataset_cls(root=root, train=True, download=True, transform=transform)
        test_set = dataset_cls(root=root, train=False, download=True, transform=transform)

        train_idx = [i for i, t in enumerate(train_set.targets) if t in binary_classes]
        test_idx = [i for i, t in enumerate(test_set.targets) if t in binary_classes]

        train_subset = relabel_subset(Subset(train_set, train_idx), train_set.targets, binary_classes)
        test_subset = relabel_subset(Subset(test_set, test_idx), test_set.targets, binary_classes)

        return train_subset, test_subset

    elif name.lower() == 'cifar10':
        transform = build_transform(grayscale=grayscale, augment=False)
        train_set = datasets.CIFAR10(root=root, train=True, download=True, transform=transform)
        test_set = datasets.CIFAR10(root=root, train=False, download=True, transform=transform)

        train_idx = [i for i, t in enumerate(train_set.targets) if t in binary_classes]
        test_idx = [i for i, t in enumerate(test_set.targets) if t in binary_classes]

        train_subset = relabel_subset(Subset(train_set, train_idx), train_set.targets, binary_classes)
        test_subset = relabel_subset(Subset(test_set, test_idx), test_set.targets, binary_classes)

        return train_subset, test_subset

    elif name.lower() == 'svhn':
        transform = build_transform(grayscale=grayscale)
        train_set = SVHN(root=root, split='train', download=True, transform=transform)
        test_set = SVHN(root=root, split='test', download=True, transform=transform)

        def filter_and_process(dataset):
            X, y = [], []
            for idx in range(len(dataset)):
                img, label = dataset[idx]
                if label in binary_classes:
                    X.append(img)
                    y.append(1 if label == binary_classes[1] else 0)
            return torch.utils.data.TensorDataset(torch.stack(X), torch.tensor(y, dtype=torch.float32))

        train_dataset = filter_and_process(train_set)
        test_dataset = filter_and_process(test_set)

        return train_dataset, test_dataset

    else:
        raise ValueError(f"[ERROR] Dataset '{name}' non pris en charge. Utilisez 'fashion_mnist', 'kmnist', 'cifar10' ou 'svhn'.")
