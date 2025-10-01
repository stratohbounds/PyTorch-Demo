# Dead-simple PyTorch interpolation demo
# Learn a 2D paraboloid: z = ax^2 + by^2 + cxy + dx + ey + f
# Compare an MLP vs bilinear interpolation on a coarse grid.

import numpy as np
import torch, torch.nn as nn, torch.optim as optim
import matplotlib.pyplot as plt
from dataclasses import dataclass

# ---------- 1) Ground-truth function ----------
@dataclass
class Paraboloid:
    a: float = 0.7; b: float = -0.4; c: float = 0.25
    d: float = 0.8; e: float = -0.5; f: float = 0.1
    def __call__(self, x, y):
        return self.a*x*x + self.b*y*y + self.c*x*y + self.d*x + self.e*y + self.f

gt = Paraboloid()
rng = np.random.default_rng(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------- 2) Training data on a coarse grid ----------
def make_training_data(n_per_dim=21):
    xs = np.linspace(0.0, 1.0, n_per_dim)
    ys = np.linspace(0.0, 1.0, n_per_dim)
    X, Y = np.meshgrid(xs, ys, indexing="xy")
    Z = gt(X, Y)
    pts  = np.stack([X.ravel(), Y.ravel()], axis=1).astype(np.float32)   # [N,2]
    vals = Z.ravel().astype(np.float32)                                  # [N]
    return pts, vals, xs, ys, Z

train_pts, train_vals, grid_xs, grid_ys, grid_Z = make_training_data(21)

# ---------- 3) Bilinear interpolation baseline ----------
def bilinear_interpolate_grid(grid_xs, grid_ys, grid_Z, qx, qy):
    M = len(grid_xs); N = len(grid_ys)
    ix = np.searchsorted(grid_xs, qx, side='right') - 1
    iy = np.searchsorted(grid_ys, qy, side='right') - 1
    ix = np.clip(ix, 0, M-2); iy = np.clip(iy, 0, N-2)
    x0 = grid_xs[ix]; x1 = grid_xs[ix+1]
    y0 = grid_ys[iy]; y1 = grid_ys[iy+1]
    dx = np.where(x1>x0, (qx-x0)/(x1-x0), 0.0)
    dy = np.where(y1>y0, (qy-y0)/(y1-y0), 0.0)
    z00 = grid_Z[iy, ix];   z10 = grid_Z[iy, ix+1]
    z01 = grid_Z[iy+1, ix]; z11 = grid_Z[iy+1, ix+1]
    z0 = z00*(1-dx) + z10*dx
    z1 = z01*(1-dx) + z11*dx
    return z0*(1-dy) + z1*dy

# ---------- 4) The model: tiny MLP ----------
class TinyMLP(nn.Module):
    def __init__(self, in_dim=2, hidden=64, out_dim=1, depth=4):
        super().__init__()
        layers = []
        dims = [in_dim] + [hidden]*(depth-1) + [out_dim]
        for i in range(len(dims)-1):
            layers.append(nn.Linear(dims[i], dims[i+1]))
            if i < len(dims)-2:
                layers.append(nn.ReLU(inplace=True))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x)

model = TinyMLP().to(device)

# ---------- 5) Train ----------
X_train = torch.from_numpy(train_pts).to(device)
y_train = torch.from_numpy(train_vals).unsqueeze(1).to(device)

opt = optim.Adam(model.parameters(), lr=5e-3)
sched = optim.lr_scheduler.StepLR(opt, step_size=60, gamma=0.5)
loss_fn = nn.MSELoss()

epochs = 120
batch_size = 256
loss_hist = []

for ep in range(1, epochs+1):
    model.train()
    perm = torch.randperm(X_train.shape[0], device=device)
    running = 0.0
    for i in range(0, len(perm), batch_size):
        idx = perm[i:i+batch_size]
        xb, yb = X_train[idx], y_train[idx]
        opt.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        loss.backward(); opt.step()
        running += loss.item() * xb.size(0)
    sched.step()
    loss_hist.append(running / X_train.size(0))

# ---------- 6) Evaluate vs bilinear ----------
def sample_queries(n=5000):
    qx = rng.random(n, dtype=np.float32)
    qy = rng.random(n, dtype=np.float32)
    z_true = gt(qx, qy).astype(np.float32)
    return qx, qy, z_true

qx, qy, z_true = sample_queries(5000)
with torch.no_grad():
    q = torch.from_numpy(np.stack([qx, qy], axis=1)).to(device)
    z_mlp = model(q).squeeze(1).cpu().numpy().astype(np.float32)
z_lin = bilinear_interpolate_grid(grid_xs, grid_ys, grid_Z, qx, qy).astype(np.float32)

mlp_mse = float(np.mean((z_mlp - z_true)**2))
lin_mse = float(np.mean((z_lin  - z_true)**2))
mlp_mae = float(np.mean(np.abs(z_mlp - z_true)))
lin_mae = float(np.mean(np.abs(z_lin  - z_true)))

print(f"Train samples: {X_train.shape[0]}")
print(f"Device: {device}")
print(f"MLP   MSE={mlp_mse:.6f}  MAE={mlp_mae:.6f}")
print(f"Linear MSE={lin_mse:.6f}  MAE={lin_mae:.6f}")

# ---------- 7) Plots ----------
plt.figure()
plt.plot(loss_hist)
plt.title("Training Loss (MSE)")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.tight_layout()
plt.savefig("training_loss.png"); plt.close()

# quick spatial error heatmaps (for intuition)
gx = np.linspace(0,1,60).astype(np.float32)
gy = np.linspace(0,1,60).astype(np.float32)
GX, GY = np.meshgrid(gx, gy, indexing="xy")
GQ = torch.from_numpy(np.stack([GX.ravel(), GY.ravel()], axis=1)).to(device)
with torch.no_grad():
    GZ_mlp = model(GQ).squeeze(1).cpu().numpy().reshape(60,60).astype(np.float32)
GZ_true = gt(GX, GY).astype(np.float32)
GZ_lin  = bilinear_interpolate_grid(grid_xs, grid_ys, grid_Z, GX.ravel(), GY.ravel()).reshape(60,60).astype(np.float32)

def save_imshow(arr, title, path):
    plt.figure(); plt.imshow(arr, origin="lower", extent=[0,1,0,1], aspect="auto")
    plt.colorbar(); plt.title(title); plt.tight_layout(); plt.savefig(path); plt.close()

save_imshow(GZ_true, "True Surface", "true_surface.png")
save_imshow(GZ_mlp - GZ_true, "MLP Error (Pred − True)", "mlp_error.png")
save_imshow(GZ_lin - GZ_true, "Bilinear Error (Pred − True)", "lin_error.png")
