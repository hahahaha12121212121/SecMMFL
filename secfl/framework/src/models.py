import torch
from torch import nn


class TwoTower(nn.Module):
    """Feature-level two-tower classifier; no pretrained weights or raw encoders."""
    def __init__(self, image_dim, text_dim, hidden, classes):
        super().__init__()
        self.image = nn.Sequential(nn.Linear(image_dim, hidden), nn.ReLU())
        self.text = nn.Sequential(nn.Linear(text_dim, hidden), nn.ReLU())
        self.head = nn.Linear(2 * hidden, classes)

    def forward(self, batch):
        return self.head(torch.cat([self.image(batch['image']), self.text(batch['text'])], dim=-1))
