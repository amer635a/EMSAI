import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


# =====================================================
# 1️⃣ MODEL
# =====================================================
class EnergyANN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(7, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 2)   # [battery_power, curtailment]
        )

    def forward(self, x):
        return self.net(x)


# =====================================================
# 2️⃣ TRAIN FUNCTION
# =====================================================
def train_model(csv_path, epochs=20, batch_size=64, lr=0.001):

    df = pd.read_csv(csv_path)

    X = df.iloc[:, 0:7].values
    Y = df.iloc[:, 7:9].values

    X_tensor = torch.tensor(X, dtype=torch.float32)
    Y_tensor = torch.tensor(Y, dtype=torch.float32)

    dataset = TensorDataset(X_tensor, Y_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = EnergyANN()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        total_loss = 0

        for batch_X, batch_Y in loader:

            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_Y)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} - Loss: {total_loss:.4f}")

    return model


# =====================================================
# 3️⃣ EVALUATION FUNCTION
# =====================================================
def evaluate_model(model, csv_path, tolerance=1.0):

    df = pd.read_csv(csv_path)

    X = df.iloc[:, 0:7].values
    Y = df.iloc[:, 7:9].values

    X_tensor = torch.tensor(X, dtype=torch.float32)

    model.eval()

    correct = 0
    total = len(df)

    with torch.no_grad():
        outputs = model(X_tensor).numpy()

        for i in range(total):
            pred = outputs[i]
            target = Y[i]

            if np.allclose(pred, target, atol=tolerance):
                correct += 1

    accuracy = (correct / total) * 100

    print("\n===== Evaluation Result =====")
    print(f"Total scenarios: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")

    return accuracy


# =====================================================
# 4️⃣ MAIN EXECUTION
# =====================================================
if __name__ == "__main__":

    # ---- TRAIN ----
    print("Training started...")
    model = train_model("ems_training_data_10000.csv", epochs=30)

    # Save model
    torch.save(model.state_dict(), "ems_model.pth")
    print("Model saved as ems_model.pth")

    # ---- EVALUATE ----
    print("\nEvaluating model...")
    evaluate_model(model, "test_1000_scenarios.csv", tolerance=1.0)