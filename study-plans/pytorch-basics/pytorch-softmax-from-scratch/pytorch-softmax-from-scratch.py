import torch

def softmax(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns a float32 probability tensor with the same shape as logits.
    """
    maximum = logits.amax(dim = -1, keepdim = True)
    shifted = logits - maximum
    exponentials = torch.exp(input = shifted)
    denominator = exponentials.sum(dim = -1, keepdim = True)
    return exponentials / denominator