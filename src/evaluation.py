"""Sample-weighted cross entropy, classification accuracy and confusion matrix."""
import numpy as np
import torch
from sklearn.metrics import confusion_matrix


@torch.no_grad()
def evaluate(model, loader, device, *, include_confusion=False):
    model.eval()
    criterion = torch.nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, count = 0.0, 0, 0
    predicted, actual = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        prediction = logits.argmax(dim=1)
        total_loss += criterion(logits, labels).item()
        correct += (prediction == labels).sum().item()
        count += labels.numel()
        if include_confusion:
            predicted.extend(prediction.cpu().tolist())
            actual.extend(labels.cpu().tolist())
    if not count:
        raise ValueError("Evaluation loader is empty")
    result = {"loss": total_loss / count, "accuracy": correct / count}
    if include_confusion:
        result["confusion_matrix"] = confusion_matrix(actual, predicted, labels=np.arange(10))
    return result
