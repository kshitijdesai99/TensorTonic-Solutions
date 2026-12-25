import torch
import torch.nn as nn

def train_with_early_stopping(model: nn.Module, train_loader: torch.utils.data.DataLoader, val_loader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: torch.optim.Optimizer, max_epochs: int, patience: int) -> dict:
    """
    Returns train_losses and val_losses as float lists, and stopped_epoch as an int.
    """
    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    counter = 0
    

    for epoch in range(max_epochs):
        model.train()
        running_train_loss = 0.0
        total_train_samples = 0

        for X, y in train_loader:
            optimizer.zero_grad()
            y_hat = model(X)
            loss = criterion(y_hat, y)
            running_train_loss += loss.item()
            loss.backward()
            optimizer.step()
            
        
        train_losses.append(running_train_loss /  len(train_loader))
    
        model.eval()
        total_val_samples = 0
        running_val_loss = 0
        with torch.no_grad():
            for X, y in val_loader:
                y_hat = model(X)
                loss = criterion(y_hat, y)
                running_val_loss += loss.item()
            
            if running_val_loss<best_val_loss:
                best_val_loss = running_val_loss
                counter = 0
            else:
                counter +=1
            val_loss = running_val_loss / len(val_loader)
            val_losses.append(running_val_loss)
        
        if counter >= patience:
            break

    return {
        "train_losses" : train_losses,
        "val_losses" : val_losses,
        "stopped_epoch" : len(val_losses)
    }