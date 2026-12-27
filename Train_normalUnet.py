import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader



mombasa = np.load(r"/kaggle/working/mombasa_dataset.npz")
nairobi = np.load(r"/kaggle/working/nairobi_dataset.npz")

X_train = np.concatenate([mombasa["X"], nairobi["X"]], axis=0)
Y_train = np.concatenate([mombasa["y"], nairobi["y"]], axis=0)

kisumu = np.load(r"/kaggle/working/kisumu_dataset.npz")

X_test = kisumu["X"]
Y_test = kisumu["y"]

solver_time_s = float(kisumu["mean_solver_s"])

class FloodDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        scales = torch.tensor([20.0, 1.0, 1.0, 1.0, 1.0, 0.5, 5.0, 200.0, 5.0], dtype=torch.float32).view(1, 9, 1, 1)

        self.X = torch.tensor(X, dtype=torch.float32) / scales
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
      return self.X[idx], self.y[idx]
train_ds = FloodDataset(X_train, Y_train)
test_ts = FloodDataset(X_test, Y_test)
train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
test_loader = DataLoader(test_ts, batch_size=4, shuffle=False)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = UNet(in_channels=9, out_channels=3).to(device)
criterion = nn.MSELoss()
optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
best_val_loss = float("inf")
for epoch in range(1, 61):
    train_loss = 0.0
    val_loss = 0.0
    model.train()
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimiser.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimiser.step()
        train_loss += loss.item()
    model.eval()
    with torch.no_grad():
        for xv, yv in test_loader:
            xv, yv = xv.to(device), yv.to(device)
            val_loss += criterion(model(xv), yv).item()
    train_loss /= len(train_loader)
    val_loss /= len(test_loader)
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), r"/kaggle/working/normal_unet_best.pt")
    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d} | Train MSE: {train_loss:.5f} | Kisumu Val MSE: {val_loss:.5f}")

model.load_state_dict(torch.load(r"/kaggle/working/normal_unet_best.pt", map_location=device))
model.eval()
test_ts.X.to(device)
with torch.no_grad():
    t0 = time.perf_counter()
    preds = model(test_ts.X.to(device))
    per_scene_s = (time.perf_counter() - t0)  / len(test_ts)
    speedup = solver_time_s / per_scene_s

    pred_h = preds[:, 0].cpu()
    true_h = test_ts.y[:, 0]
    overal_RMSE = torch.sqrt(((pred_h - true_h) ** 2).mean()).item()
    mask = true_h > 0.20; hotspot_RMSE = torch.sqrt(((pred_h[mask] - true_h[mask]) ** 2).mean()).item()
    volume_error = (torch.abs(pred_h.sum() - true_h.sum()) / true_h.sum() * 100.0).item()
    min_pred_h = pred_h.min().item()

    print(f"the overall RMSE is {overal_RMSE}, the Hotspot RMSE is {hotspot_RMSE}, the Volume Error is {volume_error}% the speedup is {speedup}x | the minimum predicted height is {min_pred_h:.4f}m ")
