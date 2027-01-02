"""
PyTorch Sequential Neural Network Blueprint (2 -> 80 -> 80 -> 1)
-----------------------------------------------------------------
Pipeline Summary:
1. Data: Prepare input features (x) and target values (y) as float tensors.
2. Model: Stack layers in order using nn.Sequential (Linear -> ReLU -> Linear).
3. Loss & Optimizer: Define MSELoss and SGD with model parameters and learning rate.
4. Training Loop: Zero gradients -> Forward pass -> Backward pass -> Step optimizer.
5. Evaluation: Use torch.no_grad() when testing on new, unseen inputs.
"""

import torch
import torch.nn as nn
from torch.optim import SGD

# 1. Data
x = torch.tensor([[6, 2], [5, 2], [1, 3], [7, 6]]).float()
y = torch.tensor([1, 5, 2, 5]).float()

# 2. Sequential Model (Input -> L1 -> L2 -> L3 -> Output)
model = nn.Sequential(
    nn.Linear(2, 80),
    nn.ReLU(),
    nn.Linear(80, 80),
    nn.ReLU(),
    nn.Linear(80, 1),
    nn.Flatten(0)  # Reshapes (4, 1) output to match 1D target shape (4,)
)

# 3. Loss Function & Optimizer
loss_fn = nn.MSELoss()
optimizer = SGD(model.parameters(), lr=0.0015)

# 4. Training Loop
losses = []
for epoch in range(1000):
    optimizer.zero_grad()             # Reset gradients from previous step
    y_pred = model(x)                 # Forward pass: compute predictions
    loss = loss_fn(y_pred, y)         # Compute Mean Squared Error loss
    loss.backward()                   # Backward pass: compute partial derivatives
    optimizer.step()                  # Update weights and biases
    losses.append(loss.item())

# 5. Check Results & Test on Unseen Data
print("True y:      ", y)
print("Predicted y: ", model(x).detach())
print(f"Final Loss:   {losses[-1]:.6f}")

x_new = torch.tensor([[5.5, 2.0], [3.0, 2.5]]).float()
with torch.no_grad():
    print("New Inputs Prediction:", model(x_new))