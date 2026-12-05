import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "target"
]

print("1. Loading and cleaning UCI Heart Disease dataset...")
df = pd.read_csv(URL, names=COLUMNS, na_values="?").dropna()

X = df.drop("target", axis=1).values
y = (df["target"] > 0).astype(np.float32).values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)


class HeartRiskNet(nn.Module):
    def __init__(self, input_features):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_features, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)


torch.manual_seed(42)
model = HeartRiskNet(X_train.shape[1])
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

print("\n2. Training PyTorch Neural Network...")
for epoch in range(1, 101):
    model.train()
    optimizer.zero_grad()
    logits = model(X_train_tensor)
    loss = criterion(logits, y_train_tensor)
    loss.backward()
    optimizer.step()

    if epoch % 20 == 0:
        print(f"   Epoch {epoch:3d}/100 | Training Loss: {loss.item():.4f}")

model.eval()
with torch.no_grad():
    test_logits = model(X_test_tensor)
    test_probs = torch.sigmoid(test_logits)
    test_preds = (test_probs >= 0.5).float()
    accuracy = (test_preds == y_test_tensor).float().mean().item() * 100

print(f"\n3. Test Accuracy: {accuracy:.2f}% (on {len(y_test)} unseen patients)")

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "scaler": scaler,
        "feature_names": COLUMNS[:-1],
    },
    "heart_model.pth",
)
print("4. Saved trained weights and scaler to 'heart_model.pth'!")