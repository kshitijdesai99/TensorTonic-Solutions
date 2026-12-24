import torch

def gradient_accumulation(w_init: torch.Tensor, micro_batches: list, lr: float, accum_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns (final_weights, last_mean_gradient) as float32 tensors.
    """
    w = w_init.detach().clone().requires_grad_(True)

    for i, (x, t) in enumerate(micro_batches, start = 1):
        y_hat = w @ x
        loss = (y_hat - t)**2
        loss.backward()

        if i % accum_steps == 0:
            mean_grad = w.grad / accum_steps

            with torch.no_grad():
                w -= lr * mean_grad

            w.grad = None

    return w.detach(), mean_grad