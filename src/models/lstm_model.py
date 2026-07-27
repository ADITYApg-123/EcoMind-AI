import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
import os

class LSTMForecaster(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        # x shape: (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # take last timestep
        return out

class LSTMTrainer:
    def __init__(self, window_size=24, hidden_size=64, num_layers=2, batch_size=64, lr=1e-3, epochs=10, patience=3):
        self.window_size = window_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.lr = lr
        self.epochs = epochs
        self.patience = patience
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    def _create_sequences(self, X: pd.DataFrame, y: pd.Series):
        X_arr = X.values
        y_arr = y.values
        
        sequences = []
        targets = []
        for i in range(len(X_arr) - self.window_size):
            sequences.append(X_arr[i : i + self.window_size])
            targets.append(y_arr[i + self.window_size])
            
        return torch.FloatTensor(np.array(sequences)), torch.FloatTensor(np.array(targets)).view(-1, 1)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        input_size = X_train.shape[1]
        self.model = LSTMForecaster(input_size, self.hidden_size, self.num_layers).to(self.device)
        
        # Temporal split for validation (last 20% of train set)
        val_split = int(len(X_train) * 0.8)
        
        X_t, y_t = self._create_sequences(X_train.iloc[:val_split], y_train.iloc[:val_split])
        X_v, y_v = self._create_sequences(X_train.iloc[val_split:], y_train.iloc[val_split:])
        
        train_loader = DataLoader(TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=False)
        val_loader = DataLoader(TensorDataset(X_v, y_v), batch_size=self.batch_size, shuffle=False)
        
        criterion = nn.MSELoss()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.epochs):
            self.model.train()
            train_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                out = self.model(batch_x)
                loss = criterion(out, batch_y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                
            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                    out = self.model(batch_x)
                    val_loss += criterion(out, batch_y).item()
                    
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            print(f"Epoch {epoch+1} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
            
            if val_loss < best_loss:
                best_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_lstm_temp.pt')
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print("Early stopping triggered.")
                    break
                    
        # Load best weights
        if best_loss != float('inf'):
            self.model.load_state_dict(torch.load('best_lstm_temp.pt', weights_only=True))
        if os.path.exists('best_lstm_temp.pt'):
            os.remove('best_lstm_temp.pt')
        
    def predict(self, X_test: pd.DataFrame) -> pd.Series:
        self.model.eval()
        
        X_arr = X_test.values
        sequences = []
        for i in range(len(X_arr) - self.window_size):
            sequences.append(X_arr[i : i + self.window_size])
            
        if len(sequences) == 0:
            return pd.Series(np.nan, index=X_test.index)
            
        seq_tensor = torch.FloatTensor(np.array(sequences)).to(self.device)
        
        with torch.no_grad():
            preds = self.model(seq_tensor).cpu().numpy().flatten()
            
        # Pad the first window_size elements with NaNs to align with original index
        full_preds = np.concatenate([np.full(self.window_size, np.nan), preds])
        return pd.Series(full_preds, index=X_test.index, name='PJME_MW_pred')

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)
        
    def load(self, path: str, input_size: int):
        self.model = LSTMForecaster(input_size, self.hidden_size, self.num_layers).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device, weights_only=True))
