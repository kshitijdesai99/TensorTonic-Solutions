import torch
import torch.nn.functional as F

def compute_loss(pred: torch.Tensor, target: torch.Tensor, method: str, delta: float = 1.0) -> torch.Tensor:
    """
    Returns a scalar float32 loss tensor connected to pred.
    """
    if method == "mse":
        error = pred - target
        mse = error.square().mean()
        return mse
        
    if method == "cross_entropy":
        correct = pred.gather(dim = 1, index = target.unsqueeze(dim = 1)).squeeze(dim=1)
        log_total = torch.logsumexp(input = pred, dim = 1)
        per_sample = log_total - correct
        cross_entropy = per_sample.mean()
        return cross_entropy
        
    if method == "huber":
        error = pred - target
        a = error.abs()
        
        losses = torch.where(
            condition = a <= delta,
            input = 0.5 * a.square(),
            other = delta * (a - 0.5 * delta)
        )

        huber = losses.mean()
        return huber