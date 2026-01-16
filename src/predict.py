# 文件: predict.py (最终版本)
import torch
from PIL import Image
import torch
import torch.nn as nn
import numpy as np
import cv2
from torchvision import models, transforms
from pathlib import Path
import os
import sys
from utils import crop_circle_region
# 假设以下模块和配置已在您的环境中定义和导入
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_SIZE = 128


# 定义固定的模型路径
FIXED_MODEL_PATH = PROJECT_ROOT / "outputs/contrast/newData/Resnet50_best_model.pth"

# -----------------------------------------------------------
# 单张预测函数
# -----------------------------------------------------------

# 🌟 关键修改: 将第一个形参改为 img_np (NumPy 数组)
def predict_single(image: np.ndarray, model_path: str = FIXED_MODEL_PATH) -> float:
    """
    单张图片预测主函数，接受 OpenCV/NumPy 数组作为输入。
    """
    
    # --- 1. 图像格式转换 (NumPy BGR -> PIL RGB) ---#输入校验与格式转换: 接收 OpenCV (NumPy) 图像，转换为 PIL 图像（RGB 格式），以适配后续处理。
    try:
        # OpenCV 默认读取 BGR 格式，需要转换为 RGB
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # 转换为 PIL Image，以便后续的裁剪和 PyTorch 转换
        pil_img = Image.fromarray(img_rgb)
    except Exception as e:
        print(f"Error processing input image array: {e}")
        return None
        
    # --- 2. 图像预处理 (裁剪) ---# 智能裁剪 (ROI Extraction): 调用之前写好的 crop_circle_region 算法，自动定位圆点、归一化亮度并裁剪出有效区域。
    preprocessed_img = crop_circle_region(pil_img)
    
    # --- 3. PyTorch 预处理 (Tensor, Normalize) ---
    _, val_t = get_transforms(IMG_SIZE) 
    x = val_t(preprocessed_img).unsqueeze(0).to(DEVICE) # 添加 batch 维度
    
    # --- 4. 模型及权重加载 (resnet50) ---
    # 这里直接实例化 resnet50
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)

    # ResNet 的最后一层叫 fc，输入是 2048 维
    model.fc = nn.Sequential(
        nn.Linear(2048, 512),
        nn.ReLU(),
        nn.Dropout(0.3), # 加点 Dropout 防止过拟合
        nn.Linear(512, 1)
    )

    model = model.to(DEVICE)
    
    
    try:
        checkpoint = torch.load(model_path, map_location=DEVICE)
        # ⚠️ 检查：如果您的检查点是字典，可能需要 model.load_state_dict(checkpoint['model_state_dict'])
        model.load_state_dict(checkpoint)
        
    except FileNotFoundError:
        print(f"Error: Model checkpoint not found at {model_path}")
        return None
    except Exception as e:
        print(f"Error loading model weights from {model_path}: {e}")
        return None
        
    model.eval()
    
    # --- 5. 预测并后处理 (防止负值) ---
    with torch.no_grad():
        output = model(x)
        
        # 应用 ReLU 逻辑，确保结果非负 (max(0, output))
        pred_non_negative = torch.relu(output)
        
        # 提取最终的非负预测值
        pred = pred_non_negative.cpu().item() 
        
    print(f"Predicted concentration (Non-Negative): {pred:.4f}")
    return pred
    
def get_transforms(img_size):
    """定义验证/预测时的转换：ToTensor 和 Normalize"""
    # 假设使用 ImageNet 均值和方差进行标准化
    NORM_MEAN = [0.485, 0.456, 0.406]
    NORM_STD = [0.229, 0.224, 0.225]

    val_transform = transforms.Compose([
        transforms.ToTensor(), # PIL Image -> Tensor, 0-255 -> 0.0-1.0
        transforms.Normalize(NORM_MEAN, NORM_STD)
    ])
    
    return None, val_transform
    
if __name__ == "__main__":
    # WARNING: 此处的调用将失败，因为主函数需要一个 NumPy 数组作为输入，
    # 而不是文件路径。此块仅用于调试，实际部署在 Flask 中。
    print("--- WARNING: 调试模块启动。请注意，直接运行此文件需要传入 NumPy 数组，示例调用将失败。---")
    # 示例调用 (如果您有测试图片，需要手动加载成 NumPy 数组)
    try:
        test_path = "data/images/example.jpg"
        if os.path.exists(test_path):
            test_img_np = cv2.imread(test_path)
            if test_img_np is not None:
                 predict_single(test_img_np)
            else:
                 print(f"Error: OpenCV could not read image at {test_path}")
        else:
            print(f"Error: Test image not found at {test_path}")
    except NameError:
        # 运行 Flask 时，此部分不会执行
        pass