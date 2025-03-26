"""Train an MLP and restore the checkpoint with lowest validation loss."""
import torch

from .evaluation import evaluate


def train_epoch(model, loader, optimizer, device):
    model.train()
    criterion = torch.nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.numel()
        correct += (logits.detach().argmax(dim=1) == labels).sum().item()
        count += labels.numel()
    if not count:
        raise ValueError("Training loader is empty")
    return total_loss / count, correct / count


def fit(model, train_loader, val_loader, optimizer, config, verbose=True):
    if config.epochs < 1:
        raise ValueError("epochs must be positive")
    best_loss, best_state, best_epoch = float("inf"), None, None
    history = []
    for epoch in range(1, config.epochs + 1):
        loss, accuracy = train_epoch(model, train_loader, optimizer, config.device)
        val = evaluate(model, val_loader, config.device)
        history.append({"epoch": epoch, "train_loss": loss, "train_accuracy": accuracy,
                        "validation_loss": val["loss"], "validation_accuracy": val["accuracy"]})
        if val["loss"] < best_loss:
            best_loss, best_epoch = val["loss"], epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        if verbose:
            print(f"Epoch {epoch:03d}/{config.epochs} | train loss={loss:.4f} | "
                  f"val loss={val['loss']:.4f} | val acc={val['accuracy']:.2%}")
    if best_state is None:
        raise FloatingPointError("No finite validation checkpoint")
    model.load_state_dict(best_state)
    return history, best_epoch
