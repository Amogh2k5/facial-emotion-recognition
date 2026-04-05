from models.cnn import EmotionCNN
import torch

model = EmotionCNN()

x = torch.randn(1, 1, 48, 48)
y = model(x)

print(y.shape)