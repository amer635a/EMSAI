"""Train the intent classifier for the EMSAI chatbot.

Usage:
    python -m ChatBot.train

Produces:
    ChatBot/chatbot_model.pth  (model weights + vocabulary + intent tags)
"""

import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from ChatBot.nlp_utils import tokenize, stem, bag_of_words
from ChatBot.model import IntentClassifier

# ── Config ──
HIDDEN_SIZE = 128
DROPOUT = 0.3
LEARNING_RATE = 0.001
EPOCHS = 1000
BATCH_SIZE = 8

INTENTS_PATH = os.path.join(os.path.dirname(__file__), "intents.json")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "chatbot_model.pth")


class IntentDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.FloatTensor(X)
        self.y = torch.LongTensor(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_training_data():
    """Load intents.json and build vocabulary + training pairs."""
    with open(INTENTS_PATH, "r") as f:
        intents = json.load(f)

    all_words = []
    tags = []
    xy = []  # (tokenized_sentence, tag)

    for intent in intents["intents"]:
        tag = intent["tag"]
        if tag not in tags:
            tags.append(tag)
        for pattern in intent["patterns"]:
            tokens = tokenize(pattern)
            all_words.extend(stem(w) for w in tokens)
            xy.append((tokens, tag))

    all_words = sorted(set(all_words))
    return all_words, tags, xy


def train():
    all_words, tags, xy = load_training_data()

    # Build training arrays
    X_train = np.array([bag_of_words(tokens, all_words) for tokens, _ in xy])
    y_train = np.array([tags.index(tag) for _, tag in xy])

    dataset = IntentDataset(X_train, y_train)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntentClassifier(
        input_size=len(all_words),
        hidden_size=HIDDEN_SIZE,
        num_classes=len(tags),
        dropout=DROPOUT,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    print("Training chatbot intent classifier...")
    print(f"  Vocabulary size : {len(all_words)}")
    print(f"  Intent classes  : {len(tags)}")
    print(f"  Training samples: {len(X_train)}")
    print(f"  Device          : {device}")

    for epoch in range(EPOCHS):
        total_loss = 0
        for batch_X, batch_y in loader:
            batch_X = batch_X.to(device)
            batch_y = batch_y.to(device)

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (epoch + 1) % 100 == 0:
            avg_loss = total_loss / len(loader)
            print(f"  Epoch [{epoch + 1:4d}/{EPOCHS}], Loss: {avg_loss:.4f}")

    # Save model + metadata
    torch.save(
        {
            "model_state": model.state_dict(),
            "input_size": len(all_words),
            "hidden_size": HIDDEN_SIZE,
            "num_classes": len(tags),
            "all_words": all_words,
            "tags": tags,
        },
        MODEL_PATH,
    )

    print(f"\nTraining complete. Model saved to {MODEL_PATH}")
    print(f"  Tags: {tags}")


if __name__ == "__main__":
    train()
