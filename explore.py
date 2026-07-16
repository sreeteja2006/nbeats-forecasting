import pandas as pd
import matplotlib.pyplot as plt

train = pd.read_csv('data/Hourly-train.csv', index_col=0)
test = pd.read_csv('data/Hourly-test.csv', index_col=0)

print("Number of series:", train.shape[0])

series_id = 'H1'
hist = train.loc[series_id].dropna().values
future = test.loc[series_id].dropna().values

print(f"History length for {series_id}: {len(hist)} hours")
print(f"Future (to predict) length: {len(future)} hours")

plt.figure(figsize=(10, 4))
plt.plot(range(len(hist)), hist, label='History (train)')
plt.plot(range(len(hist), len(hist) + len(future)), future, label='Actual future (test)', color='orange')
plt.axvline(len(hist), color='gray', linestyle='--', alpha=0.5)
plt.title(f'Series {series_id}: what N-BEATS needs to predict')
plt.xlabel('Hour')
plt.legend()
plt.tight_layout()
plt.savefig('sample_series.png', dpi=100)
print("Saved plot to sample_series.png")
