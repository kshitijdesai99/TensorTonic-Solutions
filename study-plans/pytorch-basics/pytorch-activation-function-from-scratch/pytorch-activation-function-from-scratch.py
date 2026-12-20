import torch

def activate(x: torch.Tensor, method: str = "relu") -> torch.Tensor:
    """
    Returns a float32 tensor with the same shape as x.
    """
    x = x.float()
    if method == "relu":
        return x.clamp_min(0)
    if method == "sigmoid":
        z = torch.exp(-torch.abs(x))
        return torch.where(x>=0, 1 / (1 + z), z / (1 + z))
    if method == "tanh":
        z = torch.exp(-2 * torch.abs(x))
        return torch.sign(x) * (1 - z) / (1 + z)
    if method == "leaky_relu":
        return torch.where(x > 0, x, 0.01 * x)