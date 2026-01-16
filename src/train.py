# 文件名: src/train.py
import torch
from torch.utils.data import DataLoader, random_split
from torch import nn, optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from pathlib import Path
import sys
import os
from tqdm import tqdm
import numpy as np 
import logging # 确保 logging 库可用

# --------------------------------------------------------------------------
# 注意：此文件假设您已在其他地方定义了 Logger 和相关的辅助函数 (如 train_one_epoch, validate_one_epoch)
# --------------------------------------------------------------------------

def train_model(model, train_loader, val_loader, 
                epochs, criterion, optimizer, 
                device, output_dir, patience=5, logger=None, 
                save_interval=10, log_interval=1):

    """
    核心训练函数。已集成学习率调度器和早停机制。

    Args:
        model (nn.Module): 待训练的模型。
        train_loader (DataLoader): 训练数据加载器。
        val_loader (DataLoader): 验证数据加载器。
        epochs (int): 训练周期数 (来自 CONFIG['EPOCHS'])。
        criterion (nn.Module): 损失函数。
        optimizer (optim.Optimizer): 优化器。
        device (torch.device): 训练设备。
        output_dir (Path): 模型保存路径。
        patience (int): 早停计数器最大值 (来自 CONFIG['PATIENCE'])。
        logger (logging.Logger, optional): 用于记录日志的对象。
        save_interval (int): 每 N 个 Epoch 保存一次模型检查点（除了最佳模型）。
        log_interval (int): 每 M 个 Epoch 打印并记录详细日志。
    """
    
    # === 关键修正 1: 构造最佳模型保存路径 ===
    # 使用模型类名自动生成文件名，例如：VGG -> best_vgg_reg.pth
    model_name_for_save = model.__class__.__name__.lower()
    best_model_path = Path(output_dir) / f"best_{model_name_for_save}_reg.pth"

    # ------------------ 🌟 关键修改: 学习率调度器定义 🌟 ------------------
    # 将 factor 从 0.1 改为 0.5，让学习率下降更平缓，有利于精细收敛。
    scheduler = ReduceLROnPlateau(
        optimizer, 
        mode='min', 
        factor=0.5,           # 学习率降低 50%
        patience=patience,    # 使用 CONFIG 中更大的耐心值 (如 10)
        min_lr=1e-7,          # 最小学习率限制
        # verbose=True
    )
    # ------------------------------------------------------------------------
    
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    # 确保 loader 存在且非空
    if not train_loader or not val_loader:
        if logger:
            logger.error("Train or Validation DataLoader is empty.")
        return model, {'train_loss': [], 'val_loss': []}

    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    
    history = {'train_loss': [], 'val_loss': []}
    
    model.to(device)
    
    if logger:
        logger.info(f"--- 训练开始 (Total Epochs: {epochs}, Device: {device}) ---")

    for epoch in range(epochs):
        current_epoch = epoch + 1
        
        # === 训练阶段 (略微简化 for clarity) ===
        model.train()
        total_loss = 0
        train_loop = tqdm(train_loader, desc=f"Epoch {current_epoch}/{epochs} [Train]", leave=False)
        
        for imgs, labels, _, feats in train_loop:
            imgs, labels, feats = imgs.to(device), labels.to(device), feats.to(device)
            optimizer.zero_grad()
            preds = model(imgs, feats).squeeze(1) 
            
            loss = criterion(preds, labels.float()) 
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * imgs.size(0)
            train_loop.set_postfix(loss=f"{loss.item():.4f}") 

        avg_loss = total_loss / n_train
        history['train_loss'].append(avg_loss)

        # === 验证阶段 ===
        model.eval()
        val_loss = 0
        with torch.no_grad():
            val_loop = tqdm(val_loader, desc=f"Epoch {current_epoch}/{epochs} [Val]", leave=False)
            for imgs, labels, _, feats in val_loop:
                imgs, labels, feats = imgs.to(device), labels.to(device), feats.to(device)
                
                preds = model(imgs, feats).squeeze(1)
                loss = criterion(preds, labels.float())
                
                val_loss += loss.item() * imgs.size(0)
                val_loop.set_postfix(val_loss=f"{loss.item():.4f}") 
                
        avg_val_loss = val_loss / n_val
        history['val_loss'].append(avg_val_loss)

        # ------------------ 🌟 关键修改: 学习率调度器步进 🌟 ------------------
        scheduler.step(avg_val_loss)
        # ------------------------------------------------------------------------
        
        # === 日志和保存控制逻辑 ===
        save_status = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            epochs_no_improve = 0 # 重置计数器
            # 确保父目录存在
            best_model_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), best_model_path) 
            save_status = " (Saved Best Model!)"
        else:
             epochs_no_improve += 1 # 未改善，增加计数

        # 定时打印/记录详细日志
        current_lr = optimizer.param_groups[0]['lr']
        if (current_epoch % log_interval == 0 or current_epoch == epochs) or save_status:
            log_msg = f"Epoch [{current_epoch}/{epochs}] Train Loss: {avg_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}{save_status}"
            if logger:
                logger.info(log_msg)
            else:
                print(log_msg)
            
        # ------------------ 🌟 关键修改: 早停判断 🌟 ------------------
        if epochs_no_improve >= patience:
            final_msg = f"Early stopping at epoch {current_epoch}. Validation loss did not improve for {patience} steps."
            if logger:
                logger.info(final_msg)
            else:
                print(final_msg)
            break # 退出训练循环
        # ------------------------------------------------------------------------

        # 定时保存检查点
        if save_interval > 0 and current_epoch % save_interval == 0:
            checkpoint_path = output_dir / f"checkpoint_{model_name_for_save}_epoch_{current_epoch}.pth"
            # 确保父目录存在
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), checkpoint_path)
            checkpoint_msg = f"Checkpoint saved at Epoch {current_epoch} to {checkpoint_path.name}"
            
            if logger:
                logger.info(checkpoint_msg)
            else:
                print(checkpoint_msg)

    final_msg = f"--- 训练结束。最佳验证损失: {best_val_loss:.4f} ---"
    if logger:
        logger.info(final_msg)
    else:
        print(final_msg)
        
    # === 关键修正 5: 加载最佳模型权重返回 ===
    if best_model_path.exists():
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        
    return model, history

if __name__ == "__main__":
    print("This file should primarily be run via Jupyter Notebook for flexible configuration.")