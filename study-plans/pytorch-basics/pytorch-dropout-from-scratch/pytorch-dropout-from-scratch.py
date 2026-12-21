import torch
import torch.nn as nn

class Dropout(nn.Module):
    def __init__(self, p: float = 0.5, training = True):
        super().__init__()
        self.p = p
        self.training = training

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor with the same shape as x.
        """
        if self.p == 0 or self.training == False:
            return x

        if self.p == 1:
            return x * 0

        keep = torch.rand_like(x) >= self.p
        masked = x * keep
        output = masked / (1 - self.p)
        return output
        
