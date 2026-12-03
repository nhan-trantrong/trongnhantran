import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Dữ liệu
data = {
    "x1": [40, 40, 40, 40, 50, 50, 50, 60, 60, 60, 60],
    "x2": [80, 80, 80, 80, 100, 100, 100, 120, 120, 120, 120],
    "x3": [10, 10, 20, 30, 10, 20, 30, 10, 20, 30, 30],
    "x4": [0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    "y": [153.75, 105.06, 160.11, 166.84, 158.13, 112.05, 165.17, 146.73, 150.11, 153.98, 93.60]
}
df = pd.DataFrame(data)
X = torch.tensor(df[['x1', 'x2', 'x3', 'x4']].values, dtype=torch.float32)
y = torch.tensor(df['y'].values, dtype=torch.float32).view(-1, 1)

# Hàm cơ bản mở rộng
def symbolic_features(X):
    x1 = X[:, 0:1]
    x2 = X[:, 1:2]
    x3 = X[:, 2:3]
    x4 = X[:, 3:4]
    return torch.cat([
        torch.ones_like(x1),
        x1, x2, x3, x4,
        x1**2, x2**2, x3**2,
        torch.sqrt(x1 + 1e-6),
        torch.sqrt(x2 + 1e-6),
        torch.sqrt(x3 + 1e-6),
        torch.sqrt(x4 + 1e-6),
        x1 * x2, x1 * x3, x1 * x4, x2 * x3, x2 * x4, x3 * x4,
        torch.exp(0.05 * x1),
        torch.exp(0.05 * x2),
        torch.exp(0.05 * x3),
        torch.exp(0.05 * x4),
        torch.log(1 + x1),
        torch.log(1 + x2),
        torch.log(1 + x3),
        torch.log(1 + x4)
    ], dim=1)

class SymbolicNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1, bias=False)

    def forward(self, x):
        return self.linear(symbolic_features(x))

model = SymbolicNet(input_dim=26)
optimizer = optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()
losses = []

for epoch in range(15000):
    optimizer.zero_grad()
    pred = model(X)
    loss = loss_fn(pred, y)
    loss.backward()
    optimizer.step()
    if (epoch + 1) % 100 == 0 or epoch == 0:
        print(f"Epoch {epoch + 1:4d} - Loss: {loss.item():.6f}")
    losses.append(loss.item())

# In biểu thức gần đúng
weights = model.linear.weight.detach().numpy().flatten()
basis_names = [
    "1", "x1", "x2", "x3", "x4", "x1^2", "x2^2", "x3^2", "sqrt(x1)", "sqrt(x2)", "sqrt(x3)", "sqrt(x4)",
    "x1*x2", "x1*x3", "x1*x4", "x2*x3", "x2*x4", "x3*x4",
    "exp(0.05*x1)", "exp(0.05*x2)", "exp(0.05*x3)", "exp(0.05*x4)", "log(1+x1)", "log(1+x2)", "log(1+x3)", "log(1+x4)"
]
print("Hàm gần đúng:")
for w, b in zip(weights, basis_names):
    print(f"{w:.4f} * {b}")
print(f"\nFinal MSE Loss = {losses[-1]:.6f}")

# Error
with torch.no_grad():
    y_pred = model(X)
    error = (y_pred - y).numpy()
    print("\n Error at each point (y_pred - y_true):")
    print(np.round(error, 3))

# Vẽ đồ thị loss
plt.figure()
plt.plot(losses, linewidth=2)
plt.xlabel("Epoch", fontdict={'family': 'Arial', 'size': 14})
plt.ylabel("Loss", fontdict={'family': 'Arial', 'size': 14})
plt.title("Loss over Epochs")
plt.tick_params(axis='both', labelsize=14)  # Increased from 12 to 14; adjust as needed
plt.grid(True)
plt.show()  # Or plt.savefig('loss_plot.png') to save instead

# Graph comparing experimental and predicted values
experiments = np.arange(1, len(y) + 1)
width = 0.35
plt.figure()
plt.bar(experiments - width/2, y.numpy().flatten(), width, label='Experimental')
plt.bar(experiments + width/2, y_pred.numpy().flatten(), width, label='Predicted')
plt.xlabel('Experiment', fontdict={'family': 'Arial', 'size': 14})
plt.ylabel('MF (y)', fontdict={'family': 'Arial', 'size': 14})
plt.title('Comparison of Experimental and Predicted Values')
plt.tick_params(axis='both', labelsize=14)  # Increased from 12 to 14; adjust as needed
plt.legend()
plt.grid(True)
plt.show()  # Or plt.savefig('comparison_plot.png')

# Graph showing percentage error
error_percent = ((y_pred - y) / y) * 100
plt.figure()
plt.bar(experiments, error_percent.numpy().flatten())
plt.xlabel('Experiment', fontdict={'family': 'Arial', 'size': 14})
plt.ylabel('Error (%)', fontdict={'family': 'Arial', 'size': 14})
plt.title('Percentage Error between Experimental and Predicted Values')
plt.tick_params(axis='both', labelsize=14)  # Increased from 12 to 14; adjust as needed
plt.grid(True)
plt.show()  # Or plt.savefig('error_plot.png')
