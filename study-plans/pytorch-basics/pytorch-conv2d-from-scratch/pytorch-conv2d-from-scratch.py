import torch
import torch.nn as nn

class Conv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        self.weight = nn.Parameter(
            torch.zeros(
                (out_channels, in_channels, kernel_size, kernel_size), dtype = torch.float32
            )
        )

        self.bias = nn.Parameter(
            torch.zeros(
                (out_channels, ), dtype = torch.float32
            )
        )

        self.k = kernel_size
        self.out_channels = out_channels

    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor of shape (N, out_channels, H-k+1, W-k+1).
        """
        N, in_channels, H, W = x.shape
        H_out = H - self.k + 1
        W_out = W - self.k + 1

        output = torch.zeros(N, self.out_channels, H_out, W_out)
    
        for h_out in range(H_out):
            for w_out in range(W_out):
                patch = x[:, :, h_out:h_out + self.k, w_out : w_out + self.k]
                product = patch.unsqueeze(1) * self.weight.unsqueeze(0)
                result = product.sum(
                    dim = (
                        -1,-2,-3
                    )
                )
                result += self.bias
                output[:, :, h_out, w_out] = result

        return output