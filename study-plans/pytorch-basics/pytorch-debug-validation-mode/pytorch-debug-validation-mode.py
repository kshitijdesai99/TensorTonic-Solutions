import torch
from torch import nn


def validate(model, batches) -> torch.Tensor:
    """
    Returns the concatenated validation predictions.
    """
    was_training = model.training
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in batches:
            predictions.append(model(batch))
    model.train(was_training)
    return torch.cat(predictions)
