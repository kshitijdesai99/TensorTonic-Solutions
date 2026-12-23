import torch

def ticket_probabilities(logits: torch.Tensor) -> torch.Tensor:
    """
    Returns department probabilities for each ticket.
    """
    weights =  logits - logits.amax(dim = 1, keepdim = True)
    weights = torch.exp(weights)
    totals = weights.sum(dim = 1, keepdim = True)
    return weights / totals
