import torch
from torch.utils.data import Dataset

# class FeatureDataset(Dataset):
#     def __init__(self, dataset, feature_keys):
#         self.dataset = dataset
#         self.feature_keys = feature_keys

#     def __len__(self):
#         return len(self.dataset)

#     def __getitem__(self, idx):
#         image_tensor, label, filename, features = self.dataset[idx]

#         # feature dict → 向量
#         feature_vec = torch.tensor(
#             [features[k] for k in self.feature_keys],
#             dtype=torch.float32
#         )

#         # label 是浓度值 → 回归任务 → float
#         label = torch.tensor(label, dtype=torch.float32)

#         return feature_vec, label

class FeatureDataset(Dataset):
    """
    包装 ConcentrationDataset，只返回特征向量和标签，忽略图像和文件名。
    """
    def __init__(self, raw_dataset):
        self.raw_dataset = raw_dataset

    def __len__(self):
        return len(self.raw_dataset)

    def __getitem__(self, idx):
        # ConcentrationDataset 返回: (image, label, filename, feat_vector)
        # 我们只保留 feat_vector (索引 3) 和 label (索引 1)
        _, label, _, feat_vector = self.raw_dataset[idx] 
        # ⚠️ 注意：这里返回的顺序是 (特征向量, 标签)，与 DataLoader 的解包顺序对应
        return feat_vector, label