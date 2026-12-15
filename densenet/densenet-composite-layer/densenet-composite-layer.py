import torch
import torch.nn.functional as F

def composite_layer(x: torch.Tensor, bn_gamma: torch.Tensor, bn_beta: torch.Tensor,
                    bn_mean: torch.Tensor, bn_var: torch.Tensor,
                    conv_weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    Returns the float64 output of the DenseNet composite transformation.
    """
    bn_gamma = bn_gamma.reshape(1, -1, 1, 1)
    bn_beta = bn_beta.reshape(1, -1, 1, 1)
    bn_mean = bn_mean.reshape(1, -1, 1, 1)
    bn_var = bn_var.reshape(1, -1, 1, 1)

    def batch_norm(x, mean, var, gamma, beta, eps):
        output = (gamma * (x - mean) / (var + eps) ** 0.5) + beta
        return output

    x = batch_norm(x, bn_mean, bn_var, bn_gamma, bn_beta, eps)

    x = torch.relu(x)

    x = F.conv2d(x, conv_weight, None, 1, 1)

    return x
    