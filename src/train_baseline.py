from sklearn.datasets import load_wine
import pandas as pd
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

mlflow.set_experiment("wine-quality-experiments")

data = load_wine(as_frame=True)
df = data.frame
df.to_csv("data/data.csv", index=False)

df = pd.read_csv("data/data.csv")
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

with mlflow.start_run(run_name="baseline-linear-regression"):
    model = LinearRegression()
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)

    mlflow.log_param("model_type", "LinearRegression")
    mlflow.log_metric("mse", mse)

    mlflow.sklearn.log_model(model, name="Linear_Regression_model")