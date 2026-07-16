import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# --- 1. Load Data ---
print("Loading data...")
train_df = pd.read_csv('data/Hourly-train.csv', index_col=0)
test_df = pd.read_csv('data/Hourly-test.csv', index_col=0)

LOOKBACK = 168
HORIZON = 48

X_list, y_list, scale_list = [], [], []

# Generate windows across all 414 series
print("Processing time series windows...")
for series_id, row in train_df.iterrows():
    full_series = row.dropna().values.astype(np.float32)
    if len(full_series) < (LOOKBACK + HORIZON):
        continue
    
    for i in range(len(full_series) - LOOKBACK - HORIZON + 1):
        x_window = full_series[i : i + LOOKBACK]
        y_window = full_series[i + LOOKBACK : i + LOOKBACK + HORIZON]
        
        # Local normalization to handle varying scales across series
        scale = np.mean(x_window)
        if scale == 0: scale = 1.0
            
        X_list.append(x_window / scale)
        y_list.append(y_window / scale)
        scale_list.append(scale)

X = torch.tensor(np.array(X_list))
y = torch.tensor(np.array(y_list))
print(f"Total training windows generated: {len(X)}")

# --- 2. Architecture: Stacked N-BEATS ---
class NBeatsBlock(nn.Module):
    def __init__(self, lookback, horizon, hidden=128):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(lookback, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU()
        )
        self.backcast_head = nn.Linear(hidden, lookback)
        self.forecast_head = nn.Linear(hidden, horizon)
        
    def forward(self, x):
        h = self.fc(x)
        return self.backcast_head(h), self.forecast_head(h)

class NBeatsStacked(nn.Module):
    def __init__(self, lookback, horizon, num_blocks=3, hidden=128):
        super().__init__()
        self.blocks = nn.ModuleList([NBeatsBlock(lookback, horizon, hidden) for _ in range(num_blocks)])
        
    def forward(self, x):
        # Final forecast accumulates the outputs of all blocks
        final_forecast = torch.zeros(x.shape[0], HORIZON, device=x.device)
        res_backcast = x  # The "leftover" residual signal passed to the next block
        
        for block in self.blocks:
            backcast, forecast = block(res_backcast)
            res_backcast = res_backcast - backcast  # Subtract out what this block explained
            final_forecast = final_forecast + forecast  # Add this block's predictive contribution
            
        return final_forecast

# --- 3. Training Loop ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = NBeatsStacked(LOOKBACK, HORIZON, num_blocks=3).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

X, y = X.to(device), y.to(device)

BATCH_SIZE = 1024
EPOCHS = 25

print(f"Training on {device}...")
for epoch in range(EPOCHS):
    model.train()
    permutation = torch.randperm(X.size()[0])
    epoch_loss = 0
    
    for i in range(0, X.size()[0], BATCH_SIZE):
        indices = permutation[i:i+BATCH_SIZE]
        batch_x, batch_y = X[indices], y[indices]
        
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = loss_fn(preds, batch_y
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * len(indices)
        
    print(f"Epoch {epoch+1}/{EPOCHS} | Normalized MSE: {epoch_loss / len(X):.5f}")

# --- 4. Evaluation (sMAPE metric) ---
model.eval()
smape_scores = []

print("Evaluating out-of-sample test targets...")
with torch.no_grad():
    for series_id, row in test_df.iterrows():
        train_series = train_df.loc[series_id].dropna().values.astype(np.float32)
        actual_future = row.dropna().values.astype(np.float32)
        
        # Pull last lookback window from training set to predict the test window
        x_window = train_series[-LOOKBACK:]
        scale = np.mean(x_window)
        if scale == 0: scale = 1.0
            
        x_tensor = torch.tensor(x_window / scale).unsqueeze(0).to(device)
        pred_scaled = model(x_tensor).cpu().squeeze(0).numpy()
        pred_final = pred_scaled * scale  # Rescale back to original magnitude
        
        # Calculate sMAPE for this series
        denominator = (np.abs(actual_future) + np.abs(pred_final)) / 2.0
        # Prevent division by zero
        denominator = np.where(denominator == 0, 1.0, denominator) 
        smape = np.mean(np.abs(pred_final - actual_future) / denominator) * 100
        smape_scores.append(smape)

print(f"\nMean sMAPE across all processed test series: {np.mean(smape_scores):.2f}%")

# --- 5. Visualizing a Single Test Comparison ---
# Let's plot the very last series processed for validation
plt.figure(figsize=(10, 4))
plt.plot(range(HORIZON), actual_future, label='Actual Future', color='orange')
plt.plot(range(HORIZON), pred_final, label='Stacked N-BEATS Prediction', color='blue', linestyle='--')
plt.title(f'Stacked N-BEATS Evaluation: Series {series_id}')
plt.xlabel('Hours Out')
plt.ylabel('Value')
plt.legend()
plt.tight_layout()
plt.savefig('stacked_block_result.png', dpi=100)
print("Saved performance plot to stacked_block_result.png")
