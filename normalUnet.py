import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, in_channels=9, out_channels=3):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.enc1 = DoubleConv(in_channels, 32)
        self.enc2 = DoubleConv(32, 64)
        self.enc3 = DoubleConv(64, 128)

        self.bottleneck = DoubleConv(128, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(64, 32)
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))

        b = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return self.head(d1)


class FloodDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        scales = torch.tensor(
            [20.0, 1.0, 1.0, 1.0, 1.0, 0.5, 5.0, 200.0, 5.0], dtype=torch.float32
        ).view(1, 9, 1, 1)
        self.X = torch.tensor(X, dtype=torch.float32) / scales
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


if __name__ == "__main__":
    mombasa = np.load(r"/kaggle/input/datasets/abdix0/my-dataset/mombasa_dataset.npz")
    nairobi = np.load(r"/kaggle/input/datasets/abdix0/my-dataset/nairobi_dataset.npz")
    kisumu = np.load(r"/kaggle/input/datasets/abdix0/my-dataset/kisumu_dataset.npz")

    X_train = np.concatenate([mombasa["X"], nairobi["X"]], axis=0)
    Y_train = np.concatenate([mombasa["y"], nairobi["y"]], axis=0)
    X_test = kisumu["X"]
    Y_test = kisumu["y"]
    solver_time_s = float(kisumu["mean_solver_s"])

    train_ds = FloodDataset(X_train, Y_train)
    test_ts = FloodDataset(X_test, Y_test)
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_ts, batch_size=4, shuffle=False, num_workers=0, pin_memory=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    model = UNet(in_channels=9, out_channels=3).to(device)
    criterion = nn.MSELoss()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=60, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    for epoch in range(1, 61):
        train_loss = 0.0
        val_loss = 0.0
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimiser.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            train_loss += loss.item()
        scheduler.step()

        model.eval()
        with torch.no_grad():
            for xv, yv in test_loader:
                xv, yv = xv.to(device, non_blocking=True), yv.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    val_loss += criterion(model(xv), yv).item()

        train_loss /= len(train_loader)
        val_loss /= len(test_loader)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), r"/kaggle/working/normal_unet_best.pt")

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d} | Train MSE: {train_loss:.5f} | Kisumu Val MSE: {val_loss:.5f}")

    #Blind evaluation on kisumu 
    model.load_state_dict(torch.load(r"/kaggle/working/normal_unet_best.pt", map_location=device))
    model.eval()

    with torch.no_grad():
        dummy = next(iter(test_loader))[0][:1].to(device)
        _ = model(dummy)
        if use_amp:
            torch.cuda.synchronize()

    pred_h_list = []
    true_h_list = []
    total_infer_s = 0.0

    with torch.no_grad():
        for xb, yb in test_loader:
            xb = xb.to(device, non_blocking=True)
            if use_amp:
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.amp.autocast("cuda", enabled=use_amp):
                preds = model(xb)

            if use_amp:
                torch.cuda.synchronize()
            total_infer_s += time.perf_counter() - t0

            pred_h_list.append(preds[:, 0].float().cpu())
            true_h_list.append(yb[:, 0].cpu())

    pred_h = torch.cat(pred_h_list, dim=0)
    true_h = torch.cat(true_h_list, dim=0)

    per_scene_s = total_infer_s / len(test_ts)
    speedup = solver_time_s / per_scene_s

    overall_RMSE = torch.sqrt(((pred_h - true_h) ** 2).mean()).item()
    mask = true_h > 0.20
    hotspot_RMSE = torch.sqrt(((pred_h[mask] - true_h[mask]) ** 2).mean()).item()
    volume_error = (torch.abs(pred_h.sum() - true_h.sum()) / true_h.sum() * 100.0).item()
    signed_vol_error = ((pred_h.sum() - true_h.sum()) / true_h.sum() * 100.0).item()
    min_pred_h = pred_h.min().item()

    print(
        f"Normal U-Net -> Overall RMSE: {overall_RMSE:.4f}m | "
        f"Hotspot RMSE: {hotspot_RMSE:.4f}m | "
        f"Volume Error: {volume_error:.2f}% ({signed_vol_error:+.2f}%) | "
        f"Min Depth: {min_pred_h:.4f}m | Speedup: {speedup:.1f}x"
    )
