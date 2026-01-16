# 文件名: models/vgg_attention_regressor.py (建议创建新文件)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import vgg16, VGG16_Weights # 导入 VGG16

class SpatialAttention(nn.Module):
    """
    简化的空间注意力模块：
    输入 F (B, C, H, W)，输出注意力图 M (B, 1, H, W)。
    """
    def __init__(self, in_channels):
        super().__init__()
        # 定义注意力映射的结构
        self.attention_map = nn.Sequential(
            # 使用 1x1 卷积减小通道数，进行特征聚合
            nn.Conv2d(in_channels, in_channels // 2, kernel_size=1),
            nn.ReLU(inplace=True),
            # 最终输出 1 个通道的注意力权重
            nn.Conv2d(in_channels // 2, 1, kernel_size=1),
            nn.Sigmoid() # 确保权重在 0 到 1 之间
        )

    def forward(self, x):
        return self.attention_map(x)


class VGGAttentionRegressor(nn.Module):
    """
    基于 VGG16 的化学浓度回归模型，包含空间注意力机制。
    
    该模型结构：VGG16特征提取 -> 空间注意力 -> GAP -> 回归头。
    """
    def __init__(self, pretrained=True):
        super().__init__()
        
        weights = VGG16_Weights.DEFAULT if pretrained else None
        self.base_model = vgg16(weights=weights)
        
        # VGG16的特征提取部分是 self.base_model.features
        # VGG16的最后一个卷积层的输出通道数是 512
        ATTENTION_CHANNELS = 512 
        
        # 1. 保留 VGG16 的特征提取层
        self.features = self.base_model.features
        
        # 2. 空间注意力模块
        self.attention = SpatialAttention(in_channels=ATTENTION_CHANNELS)
        
        # 3. 回归头 (接收展平后的特征)
        # VGG16 原始的分类器输入是 512 * 7 * 7 = 25088 (假设输入是 224x224)
        # 但我们使用 GAP，所以输入维度就是 ATTENTION_CHANNELS (512)
        in_features = ATTENTION_CHANNELS
        
        self.regressor_head = nn.Sequential(
            nn.Linear(535, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 1)  # 输出浓度值
        )

    def forward(self, x,feats):
        # 1. 提取特征 (输出维度: B, 512, H/32, W/32)
        features = self.features(x)

        # 2. 空间注意力
        # attn 的维度: (B, 1, H/32, W/32)
        attn = self.attention(features) 
        
        # 加权特征：使用广播机制 (B, 512, H, W) * (B, 1, H, W)
        weighted_features = features * attn 

        # 3. 全局平均池化 (GAP)
        # 将空间维度 (H, W) 平均化为 1x1，输出维度: (B, 512, 1, 1)
        out = F.adaptive_avg_pool2d(weighted_features, (1, 1))
        
        # 4. 展平 (去除 1x1 的维度)，输出维度: (B, 512)
        out = torch.flatten(out, 1) 
        #特征拼接
        fused = torch.cat([out, feats], dim=1)
        # 回归预测
        return self.regressor_head(fused)