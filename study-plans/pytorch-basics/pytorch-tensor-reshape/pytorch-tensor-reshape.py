import torch

def reshape_tensor(x: torch.Tensor, op: str) -> torch.Tensor:
    """
    Returns the reshaped float32 tensor, including a scalar tensor after a complete squeeze.
    """
    if op == "flatten":
        return x.flatten(start_dim = 0)
    if op == "squeeze":
        return x.squeeze()
    if op == "transpose":
        return x.transpose(-2, -1)
