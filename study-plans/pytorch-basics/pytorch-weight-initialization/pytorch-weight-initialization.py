import torch

def initialize_weights(fan_in: int, fan_out: int, method: str) -> torch.Tensor:
    """
    Returns a float32 weight tensor with shape (fan_out, fan_in).
    """
    family, distribution = method.split("_")
    
    if family == "xavier":
        v = 2 / (fan_in + fan_out)
    elif family == "he":
        v = 2 / fan_in
    else:
        raise ValueError

    weights = torch.empty(size = (fan_out, fan_in), dtype = torch.float32)

    if distribution == "uniform":
        lower_bound = -(3*v)**0.5
        upper_bound = (3*v)**0.5
        weights.uniform_(lower_bound, upper_bound)
    elif distribution == "normal":
        mean = 0
        std = v**0.5
        weights.normal_(mean, std)
    else:
        raise ValueError

    return weights
