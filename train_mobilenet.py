import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import numpy as np

from sklearn.metrics import classification_report

from data.loader import get_dataloaders
from models.mobilenet import MobileNetEmotion

# -------- Device -------- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------- Data -------- #
train_loader, val_loader = get_dataloaders()

# -------- Model -------- #
model = MobileNetEmotion().to(device)

for param in model.model.features.parameters():
    param.requires_grad = False

# 🔥 Unfreeze last few layers
for param in model.model.features[-3:].parameters():
    param.requires_grad = True

# -------- Class Weights -------- #
class_counts = np.array([3995, 436, 4097, 7215, 4965, 4830, 3171])
class_weights = 1. / class_counts
class_weights = class_weights / class_weights.sum()
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)

# -------- Optimizer -------- #
optimizer = optim.Adam(model.parameters(), lr=0.0001)

# -------- Training -------- #
epochs = 10

for epoch in range(epochs):
    model.train()
    correct = 0
    total = 0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        loop.set_postfix(acc=100 * correct / total)

    print(f"\nEpoch {epoch+1} Train Accuracy: {100 * correct / total:.2f}%")

    # -------- Validation -------- #
    model.eval()
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    print(f"Validation Accuracy: {100 * correct / total:.2f}%")

# -------- Final Report -------- #
print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds))

torch.save(model.state_dict(), "mobilenet_emotion.pth")