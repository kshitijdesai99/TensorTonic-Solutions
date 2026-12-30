import torch
import torch.nn as nn

def train_with_scheduler(model: nn.Module, dataloader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.StepLR, num_epochs: int) -> dict:
    """
    Returns losses and lrs as lists of Python floats in a dictionary.
    """
    losses = []
    lrs = []
    
    model.train()

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        lrs.append(optimizer.param_groups[0]["lr"])

        for X_batch, y_batch in dataloader:
            # 1. Clear gradients
            optimizer.zero_grad()
            
            # 2. Forward pass
            y_hat = model(X_batch)
            
            # 3. Record loss
            loss = criterion(y_hat, y_batch)
            epoch_loss += loss.item()
            
            # 4. Backpropogation
            loss.backward()
            
            # 5. Update parameters
            optimizer.step()

        # Calculate average epoch loss
        avg_epoch_loss = epoch_loss/len(dataloader)

        # Store average loss
        losses.append(avg_epoch_loss)
        
        # Advance scheduler
        scheduler.step()
        

    return {
        "losses" : losses,
        "lrs" : lrs
    }