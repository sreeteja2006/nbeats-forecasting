import pandas as pd
import numpy as np
import torch 
import torch.nn as nn
import matplotlib.pyplot as plt

train_df = pd.read_csv("data/Hourly-train.csv",index_col=0)
test_df = pd.read_csv("data/Hourly-test.csv",index_col=0)

LOOKBACK = 168
HORIZON = 48

X_list, y_list = [], []

for seried_id,row in train_df.iterrows():
    full_series = row.dropna().values.astype(np.float32)

    if(len(full_series) < LOOKBACK + HORIZON):
        continue

    for i in range(len(full_series) - LOOKBACK - HORIZON+1):
        x_window = full_series[i:i+LOOKBACK]
        y_window = full_series[i+LOOKBACK:i+LOOKBACK+HORIZON]

        scale = np.mean(x_window)

        if scale ==0: scale =1.0

        X_list.append(x_window/scale)
        y_list.append(y_window/scale)


X = torch.tensor(np.array(X_list))
y = torch.tensor(np.array(y_list))


class TrendBlock(nn.Module):
    def __init__(self, lookback, horizon, hidden = 256,degree =2):
        super().__init__()

        self.fc = nn.Sequential(
            nn.Linear(lookback, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )

        self.theta_b = nn.Linear(hidden, degree + 1)
        self.theta_f = nn.Linear(hidden, degree + 1)
        t_b = torch.linspace(0, 1, lookback)
        t_f = torch.linspace(0, 1, horizon)
        self.register_buffer('T_b', torch.stack([t_b**i for i in range(degree + 1)]))
        self.register_buffer('T_f', torch.stack([t_f**i for i in range(degree + 1)]))

    def forward(self, x):
        h = self.fc(x)
        
        coef_b = self.theta_b(h) # Shape: [Batch, degree + 1]
        coef_f = self.theta_f(h) # Shape: [Batch, degree + 1]
        
        backcast = torch.matmul(coef_b, self.T_b)
        forecast = torch.matmul(coef_f, self.T_f)
        
        return backcast, forecast
import numpy as np

class SeasonalityBlock(nn.Module):
    def __init__(self, lookback, horizon, hidden=256, num_harmonics=8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(lookback, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU()
        )
        
        self.theta_b = nn.Linear(hidden, 2 * num_harmonics)
        self.theta_f = nn.Linear(hidden, 2 * num_harmonics)
        
        t_b = torch.linspace(0, 1, lookback)
        t_f = torch.linspace(0, 1, horizon)
        
        S_b, S_f = [], []
        for i in range(1, num_harmonics + 1):
            S_b.extend([torch.cos(2 * np.pi * i * t_b), torch.sin(2 * np.pi * i * t_b)])
            S_f.extend([torch.cos(2 * np.pi * i * t_f), torch.sin(2 * np.pi * i * t_f)])
            
        self.register_buffer('S_b', torch.stack(S_b))
        self.register_buffer('S_f', torch.stack(S_f))
        
    def forward(self, x):
        h = self.fc(x)
        
        coef_b = self.theta_b(h)
        coef_f = self.theta_f(h)
        
        backcast = torch.matmul(coef_b, self.S_b)
        forecast = torch.matmul(coef_f, self.S_f)
        
        return backcast, forecast
class NBeatsInterpretable(nn.Module):
    def __init__(self, lookback, horizon):
        super().__init__()
        self.horizon = horizon
        
        # We use 2 Trend blocks to handle overall changes
        self.trend_blocks = nn.ModuleList([TrendBlock(lookback, horizon) for _ in range(2)])
        
        # Followed by 3 Seasonality blocks to capture overlapping cycles
        self.season_blocks = nn.ModuleList([SeasonalityBlock(lookback, horizon) for _ in range(3)])
        
    def forward(self, x):
        res = x # Initialize the residual as the raw input
        
        # Containers to accumulate our forecasts
        trend_forecast = torch.zeros(x.shape[0], self.horizon, device=x.device)
        season_forecast = torch.zeros(x.shape[0], self.horizon, device=x.device)
        
        for block in self.trend_blocks:
            b, f = block(res)
            res = res - b          # Subtract trend reconstruction from input
            trend_forecast += f    # Add trend prediction to final forecast
            
        # 2. Process Seasonality blocks (on whatever signal remains)
        for block in self.season_blocks:
            b, f = block(res)
            res = res - b          # Subtract seasonal reconstruction from input
            season_forecast += f   # Add seasonal prediction to final forecast
            
        # Combine both for the total forecast, but keep them split for tracking!
        combined_forecast = trend_forecast + season_forecast
        return combined_forecast, trend_forecast, season_forecast
# --- 3. Training Loop ---
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = NBeatsInterpretable(LOOKBACK, HORIZON).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

X, y = X.to(device), y.to(device)
BATCH_SIZE = 1024
EPOCHS = 15 # Kept short for testing

print(f"Training on {device}...")
for epoch in range(EPOCHS):
    model.train()
    permutation = torch.randperm(X.size()[0])
    epoch_loss = 0
    
    for i in range(0, X.size()[0], BATCH_SIZE):
        indices = permutation[i:i+BATCH_SIZE]
        optimizer.zero_grad()
        
        # Notice we ONLY use the final combined forecast to calculate loss.
        # The basis functions naturally force the blocks to learn the right splits.
        preds, _, _ = model(X[indices]) 
        loss = loss_fn(preds, y[indices])
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * len(indices)
        
    print(f"Epoch {epoch+1}/{EPOCHS} | MSE: {epoch_loss / len(X):.5f}")

# --- 4. Evaluate & Plot Decomposition ---
model.eval()
print("Generating decomposition plot for a test series...")

with torch.no_grad():
    train_series = train_df.iloc[-1].dropna().values.astype(np.float32)
    actual_future = test_df.iloc[-1].dropna().values.astype(np.float32)
    
    x_window = train_series[-LOOKBACK:]
    scale = np.mean(x_window)
    if scale == 0: scale = 1.0
        
    x_tensor = torch.tensor(x_window / scale).unsqueeze(0).to(device)
    pred_final, pred_trend, pred_season = model(x_tensor)
    
    # Rescale outputs back to original real-world magnitude
    pred_final = pred_final.cpu().squeeze(0).numpy() * scale
    pred_trend = pred_trend.cpu().squeeze(0).numpy() * scale
    pred_season = pred_season.cpu().squeeze(0).numpy() * scale

# Plotting the separated components
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 8), sharex=True)

ax1.plot(actual_future, label='Actual Future', color='orange')
ax1.plot(pred_final, label='Combined Forecast', color='blue', linestyle='--')
ax1.set_title("Total Prediction vs Actual")
ax1.legend()

ax2.plot(pred_trend, label='Trend Component (Polynomial)', color='green')
ax2.set_title("Isolated Trend")
ax2.legend()

ax3.plot(pred_season, label='Seasonality Component (Fourier)', color='purple')
ax3.set_title("Isolated Seasonality")
ax3.legend()

plt.tight_layout()
plt.savefig('interpretable_decomposition.png', dpi=100)
print("Saved decomposition plot to interpretable_decomposition.png")
