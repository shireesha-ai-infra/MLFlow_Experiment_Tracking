from sklearn.ensemble import RandomForestRegressor
import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
import pandas as pd
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

mlflow.set_experiment("wine-quality-experiments")

data = load_wine(as_frame=True)
df = data.frame
df.to_csv("data/data.csv", index=False)

df = pd.read_csv("data/data.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

with mlflow.start_run(run_name="random-forest"):
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=5,
        random_state=42
    )

    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)

    mlflow.log_param("model_type", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 5)

    mlflow.log_metric("mse", mse)
    mlflow.sklearn.log_model(model, name="RandomForest_model")