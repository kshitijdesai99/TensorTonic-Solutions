import torch
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

def create_balanced_loader(features: torch.Tensor, labels: torch.Tensor, batch_size: int) -> DataLoader:
    """
    Returns a DataLoader with inverse-frequency sampling and replacement.
    """
    counts = torch.bincount(labels)
    row_counts = counts[labels]
    weights = 1/row_counts

    sampler = WeightedRandomSampler(
        weights = weights,
        num_samples = len(labels),
        replacement = True
    )

    dataset = TensorDataset(features, labels)

    return DataLoader(
        dataset = dataset,
        batch_size = batch_size,
        sampler = sampler,
        drop_last = False
    )
