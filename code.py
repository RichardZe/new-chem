from datasets import load_dataset
from pathlib import Path
import pandas as pd
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, confusion_matrix, ConfusionMatrixDisplay

PROJECT_PATH = "/home/bio/lhz/NewChem"
IMG_PATH = Path(PROJECT_PATH) / "data/images_crop"
CSV_PATH = Path(PROJECT_PATH) / "data/labels.csv"
SAVE_PATH = Path(PROJECT_PATH) / "data/output/ResNet50_best_model.pth" 

dataset = load_dataset(
    "imagefolder",
    data_dir=IMG_PATH,
)

def convert_label(example):
    # label is the folder name, but HFDataset turns it into an int class id.
    # Need to convert back.
    folder_names = dataset['train'].features['label'].names
    class_name = folder_names[example['label']]
    example['label'] = float(class_name)
    return example
dataset = dataset.map(convert_label)

splits = dataset['train'].train_test_split(test_size=0.2, seed=42)
train_data = splits['train']
test_data = splits['test']

model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
num_ftrs = model.fc.in_features 
model.fc = nn.Linear(num_ftrs, 1)
model = model.cuda()
model.eval()

criterion = nn.SmoothL1Loss(beta=1.0)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=2)
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),# 尝试提高分辨率 224——》320
    # --- 新增增强 ---
    transforms.RandomHorizontalFlip(p=0.5), # 随机水平翻转
    transforms.RandomRotation(degrees=15),  # 随机旋转 +/- 15度
    transforms.ColorJitter(brightness=0.1, contrast=0.1), # 轻微改变亮度对比度
    # ---------------
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

# 测试集不要增强，只保留 Resize 和 Normalize
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

class MyDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None): # 接收 transform 参数
        self.dataset = dataset
        self.transform = transform
    def __len__(self):  # 【关键修复】必须包含这个方法
        return len(self.dataset)
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        img = self.transform(sample['image']) # 使用传入的 transform
        label = torch.tensor(sample['label'], dtype=torch.float32)
        return img, label
train_loader = DataLoader(MyDataset(train_data, transform=train_transform), batch_size=16, shuffle=True)
test_loader = DataLoader(MyDataset(test_data, transform=test_transform), batch_size=16, shuffle=False)


print("Start Training...")
model.train()
epochs=80

best_test_loss = float('inf') 
for epoch in range(epochs):

    model.train()
    train_loss = 0
    for imgs, labels in train_loader:
        imgs, labels = imgs.cuda(), labels.cuda().unsqueeze(1)
        optimizer.zero_grad()
        outputs = model(imgs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
    avg_train_loss = train_loss / len(train_loader)
    
   
    model.eval()
    test_loss = 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.cuda(), labels.cuda().unsqueeze(1)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()
    avg_test_loss = test_loss / len(test_loader)
    
    
    scheduler.step(avg_test_loss)
    current_lr = optimizer.param_groups[0]['lr']
    
    save_msg = ""
    if avg_test_loss < best_test_loss:
        best_test_loss = avg_test_loss
        torch.save(model.state_dict(), SAVE_PATH)
        save_msg = "-> 🏆 Best Test Model Saved!"
        
    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {avg_train_loss:.4f} | Test Loss: {avg_test_loss:.4f} | LR: {current_lr:.6f} {save_msg}")
print("End Training...")

print("\nStart Testing...")
model.eval()
trues = []
preds = []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs = imgs.cuda()
        outputs = model(imgs)
        trues.extend(labels.numpy())
        preds.extend(outputs.cpu().numpy().flatten())

trues = np.array(trues)
preds = np.array(preds)

rmse = np.sqrt(mean_squared_error(trues, preds))
mae = mean_absolute_error(trues, preds)
r2 = r2_score(trues, preds)

print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"R2:   {r2:.4f}")
