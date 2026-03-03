"""Intent classification neural network for EMSAI chatbot."""

import torch.nn as nn


class IntentClassifier(nn.Module):
    """Feedforward NN: bag-of-words -> intent class.

    Architecture: input -> 128 -> ReLU -> Dropout -> 128 -> ReLU -> Dropout -> num_classes
    """

    def __init__(self, input_size, hidden_size=128, num_classes=16, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x):
        return self.net(x)
