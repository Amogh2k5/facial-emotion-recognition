import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

from data.loader import get_dataloaders
from models.cnn import EmotionCNN

# -------- Device -------- #
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -------- Data -------- #
train_loader, val_loader = get_dataloaders()

# -------- Model -------- #
model = EmotionCNN().to(device)

# -------- Loss & Optimizer -------- #
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# -------- Training -------- #
epochs = 10

for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")

    for images, labels in loop:
        images, labels = images.to(device), labels.to(device)

        # Forward
        outputs = model(images)
        loss = criterion(outputs, labels)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Metrics
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        loop.set_postfix(
            loss=loss.item(),
            acc=100. * correct / total
        )

    print(f"Epoch {epoch+1} Loss: {total_loss:.4f}, Accuracy: {100 * correct / total:.2f}%")

    # -------- Validation -------- #
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    print(f"Validation Accuracy: {100 * correct / total:.2f}%\n")

    all_preds = []
all_labels = []

model.eval()

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# -------- Confusion Matrix -------- #
cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:\n", cm)

# -------- Classification Report -------- #
print("\nClassification Report:\n")
print(classification_report(all_labels, all_preds))