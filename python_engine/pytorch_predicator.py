"""
"""
import torch  
import torch.nn as nn     
import torch.optim as optim

import pandas as pd  
import matplotlib.pyplot as plt 
from sklearn.preprocessing import StandardScaler

import mlflow
mlflow.set_experiment("Portfolio_Modeling")


class Market_Environment:
    def __init__(self, csv_path, target_col='Close'):
        self.csv_path = csv_path
        self.target_col = target_col
        self.scaler = StandardScaler()

    def load_data(self):
        df = pd.read_csv(self.csv_path).dropna()
        df['Target'] = df[self.target_col].shift(-1)
        df.dropna(inplace=True)
        features = df.drop(columns=['Target'])
        targets = df['Target']

        X_scaled = self.scaler.fit_transform(features)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
        y_tensor = torch.tensor(targets.values, dtype=torch.float32).unsqueeze(1)

        return X_tensor, y_tensor

    
    
class ModelTrainer:
    def __init__(self, input_dim, hidden_dim=64, lr=0.001, ticker="Unknown"):
        self.model = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.ticker = ticker
        self.lr = lr
        self.hidden_dim = hidden_dim

    def train(self, X, y, epochs=100):
        with mlflow.start_run(run_name=self.ticker):
            mlflow.log_param("learning_rate", self.lr)
            mlflow.log_param("hidden_dim", self.hidden_dim)
            mlflow.log_param("epochs", epochs)

            for epoch in range(epochs):
                self.model.train()
                outputs = self.model(X)
                loss = self.criterion(outputs, y)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                if epoch % 10 == 0:
                    print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
                    mlflow.log_metric("loss", loss.item(), step=epoch)

            # Save model
            mlflow.pytorch.log_model(self.model, artifact_path="model")

    
class ModelEvaluator:
    def __init__(self, model):
        self.model = model

    def evaluate(self, X, y, label="Asset"):
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X).squeeze()
            true = y.squeeze()

        mse = nn.functional.mse_loss(preds, true)
        print(f"{label} Evaluation MSE: {mse.item():.4f}")
        mlflow.log_metric(f"{label}_MSE", mse.item())

        # Optional: save plot
        plt.figure()
        plt.plot(true.numpy(), label='True')
        plt.plot(preds.numpy(), label='Predicted')
        plt.title(f"{label} Predictions vs True")
        plt.legend()
        plot_path = f"{label}_prediction_plot.png"
        plt.savefig(plot_path)
        mlflow.log_artifact(plot_path)
        plt.close()
        
def run_portfolio(portfolio: list, data_dir="data/raw"):
    results = {}

    for ticker in portfolio:
        print(f"\n📈 Processing {ticker}...")

        csv_path = f"{data_dir}/Cleaned_{ticker}.csv"
        env = Market_Environment(csv_path)
        X, y = env.load_data()

        trainer = ModelTrainer(input_dim=X.shape[1], ticker=ticker)
        trainer.train(X, y)

        evaluator = ModelEvaluator(trainer.model)
        evaluator.evaluate(X, y, label=ticker)

        results[ticker] = {
            "model": trainer.model,
            "X": X,
            "y": y
        }

    return results
