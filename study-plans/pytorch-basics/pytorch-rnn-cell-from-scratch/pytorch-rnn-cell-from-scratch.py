import torch
import torch.nn as nn

class RNNCell(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        def make_W(hidden_size, input_size):
            W = nn.Parameter(
                torch.zeros(
                    (hidden_size, input_size),
                    dtype = torch.float32
                )
            )
            return W

        def make_b():
            b = nn.Parameter(
                torch.zeros(
                    (hidden_size, ),
                    dtype = torch.float32
                )
            )

            return b

        self.W_ih = make_W(hidden_size, input_size)
        self.W_hh = make_W(hidden_size, hidden_size)
        self.b_ih = make_b()
        self.b_hh = make_b()

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor) -> torch.Tensor:
        """
        Returns a float32 hidden-state tensor of shape (batch, hidden_size).
        """
        A = x @ self.W_ih.T + self.b_ih
        B = h_prev @ self.W_hh.T + self.b_hh
        H_new = torch.tanh(A + B)

        return H_new