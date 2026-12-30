import math

def warmup_cosine_schedule(base_lr: float, warmup_steps: int, total_steps: int) -> list[float]:
    """
    Returns one Python float learning rate per step.
    """
    lrs = []
    for step in range(0, warmup_steps):
        lrs.append(base_lr*(step + 1)/warmup_steps)

    for step in range(warmup_steps, total_steps):
        lrs.append(base_lr/2 * (1 + math.cos(math.pi * (step - warmup_steps )/(total_steps - warmup_steps ) )))

    return lrs

    