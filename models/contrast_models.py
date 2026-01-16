# 文件名: models/contrast_models.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    resnet50, ResNet50_Weights, 
    # === 关键修正：导入 DenseNet ===
    densenet121, DenseNet121_Weights, # <--- 新增这行导入,
    efficientnet_b0, EfficientNet_B0_Weights
)

# --- 辅助函数：替换回归头 ---
def make_regressor(in_features):
    """创建统一的回归头"""
    return nn.Sequential(
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(512, 1)
    )

# --- 1. ResNet-50 Regressor ---
# class ResNetRegressor(nn.Module):
#     """基于 ResNet-50 的回归模型"""
#     def __init__(self, pretrained=True):
#         super().__init__()
#         weights = ResNet50_Weights.DEFAULT if pretrained else None
#         self.base_model = resnet50(weights=weights)
        
#         in_features = self.base_model.fc.in_features # 2048
        
#         self.regressor_head = replace_classifier_with_regressor(in_features)
#         self.base_model.fc = nn.Identity()

#     def forward(self, x):
#         # 完整的 ResNet-50 前向传播（包括 Global Avg Pooling）
#         x = self.base_model(x) # 调用基模型的 forward 会执行所有层直到展平
#         return self.regressor_head(x)
class ResNetRegressor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        self.base_model = resnet50(weights=weights)

        self.feature_dim = self.base_model.fc.in_features  # 2048
        self.base_model.fc = nn.Identity()

        # CNN 2048 + 手工特征 23
        self.regressor_head = make_regressor(self.feature_dim + 23)

    def forward(self, x, feats):
        img_feat = self.base_model(x)       # (B,2048)
        fused = torch.cat([img_feat, feats], dim=1)
        return self.regressor_head(fused)


# --- 2. DenseNet-121 Regressor ---
# class DenseNetRegressor(nn.Module):
#     """
#     基于 DenseNet121 的化学浓度回归模型，包含空间注意力机制。
#     """
#     def __init__(self, pretrained=True):
#         super().__init__()
        
#         # 实际项目中，如果您不想依赖 torchvision，请替换为自定义的 DenseNet 实例
#         # self.base_model = MyDenseNet121(pretrained=pretrained)
#         self.base_model = densenet121(pretrained=pretrained)
        
#         # --- 替换分类头为回归头 ---
#         in_features = self.base_model.classifier.in_features
#         # DenseNet121的特征输出通道数是1024
        
#         # 1. 自定义回归头 (MLP)
#         self.regressor_head = nn.Sequential(
#             nn.Linear(in_features, 512),
#             nn.ReLU(),
#             nn.Dropout(0.2),
#             nn.Linear(512, 1)  # 输出浓度值
#         )
        
#         # 替换原分类器
#         self.base_model.classifier = nn.Identity()

#         # --- 空间注意力模块（用于加权特征）---
#         # DenseNet121 输出通道数是 1024
#         ATTENTION_CHANNELS = 1024 
#         self.attention = nn.Sequential(
#             nn.Conv2d(ATTENTION_CHANNELS, 512, 1),
#             nn.ReLU(inplace=True),
#             nn.Conv2d(512, 1, 1),
#             nn.Sigmoid()
#         )

#     def forward(self, x):
#         # 1. 提取特征
#         features = self.base_model.features(x)

#         # 2. 空间注意力
#         attn = self.attention(features)
#         weighted_features = features * attn # 广播相乘

#         # 3. 全局平均池化
#         # 使用自适应池化，确保输出尺寸是 (B, C, 1, 1)
#         out = F.adaptive_avg_pool2d(weighted_features, (1, 1))
#         out = torch.flatten(out, 1) # 展平为 (B, 1024)

#         # 4. 回归预测
#         return self.regressor_head(out)
class DenseNetRegressor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.base_model = densenet121(pretrained=pretrained)

        ATTENTION_CHANNELS = 1024
        self.attention = nn.Sequential(
            nn.Conv2d(ATTENTION_CHANNELS, 512, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 1, 1),
            nn.Sigmoid()
        )

        # 1024 (DenseNet GAP) + 23
        self.feature_dim = 1024
        self.regressor_head = make_regressor(self.feature_dim + 23)

        self.base_model.classifier = nn.Identity()

    def forward(self, x, feats):
        features = self.base_model.features(x)
        attn = self.attention(features)
        weighted = features * attn

        out = F.adaptive_avg_pool2d(weighted, (1, 1))
        img_feat = torch.flatten(out, 1)        # (B,1024)

        fused = torch.cat([img_feat, feats], dim=1)
        return self.regressor_head(fused)


# --- 3. EfficientNet-B0 Regressor ---
# class EfficientNetRegressor(nn.Module):
#     """基于 EfficientNet-B0 的回归模型"""
#     def __init__(self, pretrained=True):
#         super().__init__()
#         weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
#         self.base_model = efficientnet_b0(weights=weights)
        
#         # EfficientNet 的分类器是 self.base_model.classifier
#         # 其输入维度是 self.base_model.classifier[1].in_features (1280)
#         in_features = self.base_model.classifier[1].in_features

#         self.regressor_head = replace_classifier_with_regressor(in_features)
        
#         # 替换 EfficientNet 的分类器
#         self.base_model.classifier = nn.Sequential(
#             self.base_model.classifier[0], # Dropout层
#             self.regressor_head
#         )

#     def forward(self, x):
#         # 完整的 EfficientNet-B0 前向传播
#         return self.base_model(x)
class EfficientNetRegressor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.base_model = efficientnet_b0(weights=weights)

        self.feature_dim = self.base_model.classifier[1].in_features  # 1280
        
        # 替换分类器为 identity，让我们自己处理
        self.base_model.classifier = nn.Identity()

        self.regressor_head = make_regressor(self.feature_dim + 23)

    def forward(self, x, feats):
        img_feat = self.base_model(x)           # (B,1280)
        fused = torch.cat([img_feat, feats], dim=1)
        return self.regressor_head(fused)
