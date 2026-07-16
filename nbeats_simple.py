import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

train = pd.read_csv('data/Hourly-train.csv', index_col=0)
series_id = 'H1'
full_series = train.loc[series_id].dropna().values.astype(np.float32)

LOOKBACK = 168   # how many past hours the model gets to see (7 days)
HORIZON = 48     # how many future hours it must predict

X, y = [], []
for i in range(len(full_series) - LOOKBACK - HORIZON):
    X.append(full_series[i : i + LOOKBACK])
    y.append(full_series[i + LOOKBACK : i + LOOKBACK + HORIZON])
X = torch.tensor(np.array(X))
y = torch.tensor(np.array(y))
print(f"Built {len(X)} training examples from series {series_id}")

class NBeatsBlock(nn.Module):
    def __init__(self, lookback, horizon, hidden=128):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(lookback, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.backcast_head = nn.Linear(hidden, lookback)
        self.forecast_head = nn.Linear(hidden, horizon)

    def forward(self, x):
        h = self.layers(x)
        backcast = self.backcast_head(h)
        forecast = self.forecast_head(h)
        return backcast, forecast

model = NBeatsBlock(LOOKBACK, HORIZON)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.MSELoss()

EPOCHS = 200
for epoch in range(EPOCHS):
    optimizer.zero_grad()
    backcast, forecast = model(X)
    loss = loss_fn(forecast, y) + loss_fn(backcast, X)
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        print(f"Epoch {epoch}: loss = {loss.item():.2f}")

model.eval()
with torch.no_grad():
    last_input = torch.tensor(full_series[-LOOKBACK-HORIZON:-HORIZON]).unsqueeze(0)
    _, pred = model(last_input)
    actual = full_series[-HORIZON:]

plt.figure(figsize=(10, 4))
plt.plot(range(HORIZON), actual, label='Actual', color='orange')
plt.plot(range(HORIZON), pred.squeeze().numpy(), label='Predicted', color='blue')
plt.title(f'Single-block N-BEATS forecast vs actual ({series_id})')
plt.legend()
plt.tight_layout()
plt.savefig('single_block_result.png', dpi=100)
print("Saved plot to single_block_result.png")
