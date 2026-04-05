import torch
import torch.nn as nn
from torchvision import models

class MobileNetEmotion(nn.Module):
    def __init__(self):
        super(MobileNetEmotion, self).__init__()

        # Load pretrained MobileNetV2
        self.model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        
        # Replace classifier
        self.model.classifier[1] = nn.Linear(
            self.model.last_channel, 7
        )

    def forward(self, x):
        return self.model(x)