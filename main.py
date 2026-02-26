import pandas as pd
import torch
import numpy as np


def evaluate_model(model, csv_path, tolerance=1.0):
    """
    Evaluate trained model on test CSV.
    Returns accuracy percentage.
    """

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

            # Check if both outputs are within tolerance
            if np.allclose(pred, target, atol=tolerance):
                correct += 1

    accuracy = (correct / total) * 100

    print(f"Total scenarios: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {accuracy:.2f}%")

    return accuracy