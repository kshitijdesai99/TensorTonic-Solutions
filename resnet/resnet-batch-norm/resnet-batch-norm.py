import torch

def batch_norm_block(
    x: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    gamma1: torch.Tensor,
    beta1: torch.Tensor,
    gamma2: torch.Tensor,
    beta2: torch.Tensor,
    mode: str,
) -> dict:
    """
    Returns a dictionary with output, a tensor with the shape and dtype of x, and mode, the supplied string.
    """
    def batch_norm(V, gamma, beta):
        # 1. Calculate mean of each column
        mean = torch.mean(V, dim = 0) # dim control column wise
        
        # 2. Calculate the population variance of each column
        var = torch.var(V, dim = 0, correction=0) # correction means you divide by N and not N-1
        
        # 3. Normalize, scale and shift
        output = (gamma * (V - mean) / (var + 10**-5)**0.5) + beta

        return output

    if mode == "post":
        # post activation block
        a = x @ W1
        b = batch_norm(a, gamma1, beta1)
        c = torch.relu(b)
        d = c @ W2
        e = batch_norm(d, gamma2, beta2)
        f = e + x
        y = torch.relu(f)
    else:
        # pre activation block
        a = batch_norm(x, gamma1, beta1)
        b = torch.relu(a)
        c = b @ W1
        d = batch_norm(c, gamma2, beta2)
        e = torch.relu(d)
        f = e @ W2
        y = f + x

    return {
        "output" : y,
        "mode" : mode
    }