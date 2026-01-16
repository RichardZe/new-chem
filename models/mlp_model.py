# 文件：models.mlp_model.py
import torch
import torch.nn as nn

class MLPRegressor(nn.Module):
    def __init__(self, input_dim=8):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 32),   # 8 → 32
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(32, 16),          # 32 → 16
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(16, 1)            # 输出 1
        )

    def forward(self, x):
        return self.model(x)
