import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error

# -----------------------------
# Reproducibility
# -----------------------------
torch.manual_seed(42)

# -----------------------------
# MLflow experiment
# -----------------------------
mlflow.set_experiment("wine-quality-experiments")

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/data.csv")
X = df.drop("target", axis=1).values
y = df["target"].values

# Scale features (important for NN)
scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

# -----------------------------
# Define Neural Network
# -----------------------------
class RegressionNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.model(x)

model = RegressionNN(input_dim=X_train.shape[1])

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# MLflow run
# -----------------------------
with mlflow.start_run(run_name="neural-network-regression"):
    # Log parameters
    mlflow.log_param("model_type", "NeuralNetwork")
    mlflow.log_param("hidden_layers", "64-32")
    mlflow.log_param("learning_rate", 0.001)
    mlflow.log_param("epochs", 100)
    mlflow.log_param("optimizer", "Adam")

    # Training loop
    for epoch in range(100):
        model.train()
        optimizer.zero_grad()

        preds = model(X_train)
        loss = criterion(preds, y_train)
        loss.backward()
        optimizer.step()

        # Log training loss per epoch
        mlflow.log_metric("train_loss", loss.item(), step=epoch)

    # Evaluation
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test)
        mse = mean_squared_error(
            y_test.numpy(), test_preds.numpy()
        )

    mlflow.log_metric("mse", mse)

    # Log model artifact
    mlflow.pytorch.log_model(model, name="Neural_network_model")