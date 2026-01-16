import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from feature_dataset import FeatureDataset
from MLPRegressor import MLPRegressor

# 你的特征 key（必须与你 feature dict 中的 key 一一对应）
# feature_keys = [
#     'R_mean','G_mean','B_mean','R_std','G_std','B_std',
#     'L_mean','A_mean','B_mean','L_std','A_std','B_std',
#     'H_mean','S_mean','V_mean','H_std','S_std','V_std',
#     'R_ratio_mean','G_ratio_mean','B_ratio_mean',
#     'RG_diff_mean','RB_diff_mean','GB_diff_mean'
# ]
feature_keys = [
    'R_mean','B_mean','R_std',
    'H_mean','S_mean','H_std','S_std','R_ratio_mean'
]

# 加载你的原 dataset，例如：
# from dataset_preprocess import ConcentrationDataset
# full_dataset = ConcentrationDataset(...)

feature_dataset = FeatureDataset(full_dataset, feature_keys)

# Train / Test split
train_size = int(0.8 * len(feature_dataset))
test_size = len(feature_dataset) - train_size
train_set, test_set = random_split(feature_dataset, [train_size, test_size])

train_loader = DataLoader(train_set, batch_size=32, shuffle=True)
test_loader = DataLoader(test_set, batch_size=32)

# 创建回归模型
input_dim = len(feature_keys)
model = MLPRegressor(input_dim).cuda()

criterion = nn.MSELoss()   # ⭐ 回归损失
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Training
for epoch in range(50):
    model.train()
    train_loss = 0

    for features, labels in train_loader:
        features = features.cuda()
        labels = labels.cuda().unsqueeze(1)  # ⭐ shape=[B,1]

        preds = model(features)
        loss = criterion(preds, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    print(f"Epoch {epoch}: Train MSE={train_loss:.4f}")

# Test
model.eval()
test_loss = 0
with torch.no_grad():
    for features, labels in test_loader:
        features = features.cuda()
        labels = labels.cuda().unsqueeze(1)
        preds = model(features)
        loss = criterion(preds, labels)
        test_loss += loss.item()

print(f"\nFinal Test MSE: {test_loss:.4f}")
