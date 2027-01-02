import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        def make_conv():
            return nn.Conv2d(
                in_channels=channels,
                out_channels=channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=True
            )
        def make_bn():
            return nn.BatchNorm2d(
                num_features = channels,
                eps = 1e-5,
                momentum = 0.1,
                affine = True,
                track_running_stats = True
            )
        
        self.conv1 = make_conv()
        self.conv2 = make_conv()

        self.bn1 = make_bn()
        self.bn2 = make_bn()
        

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 tensor with the same shape as x.
        """
        output = torch.relu(
            x + (
                self.bn2(
                    self.conv2(
                        torch.relu(
                            self.bn1(
                                self.conv1(x)
                            )
                        )
                    )
                )
            )
        )

        return output
