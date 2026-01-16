import logging
import time
from pathlib import Path
import torch
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error
import numpy as np
from PIL import Image
from typing import Optional, Union
import cv2
#裁剪图像
def crop_circle_region(
    image: Union[Image.Image, np.ndarray], 
    output_size: int = 128, 
    padding: int = 10
) -> Optional[Image.Image]:
    """
    对单张图像(PIL或OpenCV NumPy数组)进行圆点检测、亮度归一化并裁剪。
    不保存文件，直接返回裁剪后的图像对象(PIL Image)。
    
    Args:
        image (PIL.Image or np.ndarray): 输入的图像对象。如果是numpy数组，默认为BGR格式(OpenCV标准)。
        output_size (int): 输出图像的尺寸
        padding (int): 裁剪时的额外边距

    Returns:
        PIL.Image | None: 裁剪后的图像对象，如果发生严重错误返回 None
    """
    
    # 定义目标亮度中值 (OpenCV LAB 空间 L通道范围 0-255)
    TARGET_MEDIAN_L = 130 

    try:
        # 0. 【关键修改】处理 NumPy 输入 (OpenCV BGR -> PIL RGB)
        if isinstance(image, np.ndarray):
            # OpenCV 读取的是 BGR，需要转换为 RGB 以供 PIL 使用
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image_rgb)

        # 1. 确保图像格式正确
        if image.mode != "RGB":
            image = image.convert("RGB")
            
        orig_W, orig_H = image.size
        img_np_original_for_processing = np.array(image)
        
        # ======================================================
        # 2. 霍夫检测 (降采样检测 + 坐标还原)
        # ======================================================
        DETECTION_TARGET_DIM = 1024
        scale_factor = 1.0
        max_dim = max(orig_W, orig_H)
        
        gray_full_original = cv2.cvtColor(img_np_original_for_processing, cv2.COLOR_RGB2GRAY)
        detection_gray = gray_full_original
        
        # 如果图像过大，进行降采样以加速检测
        if max_dim > DETECTION_TARGET_DIM:
            scale_factor = DETECTION_TARGET_DIM / max_dim
            new_W = int(orig_W * scale_factor)
            new_H = int(orig_H * scale_factor)
            detection_gray = cv2.resize(gray_full_original, (new_W, new_H), interpolation=cv2.INTER_AREA)
            
        gray_blur_small = cv2.GaussianBlur(detection_gray, (9, 9), 2)
        small_H, small_W = gray_blur_small.shape
        small_center = np.array([small_W / 2, small_H / 2])

        hough_dp = 2.0
        hough_param2 = 40

        circles = cv2.HoughCircles(
            gray_blur_small,
            cv2.HOUGH_GRADIENT,
            dp=hough_dp,
            minDist=small_H / 5,
            param1=100,
            param2=hough_param2,
            minRadius=int(20 * scale_factor),
            maxRadius=min(small_H, small_W) // 2,
        )

        best_circle_original_scale = None

        if circles is not None:
            circles_found = circles[0]
            best_score = -float('inf')
            best_circle_small = None

            # 寻找最接近中心的圆
            for (sx, sy, sr) in circles_found:
                dist_to_center = np.linalg.norm(np.array([sx, sy]) - small_center)
                score = -dist_to_center # 距离越小分数越高
                
                if score > best_score:
                    best_score = score
                    best_circle_small = (sx, sy, sr)
            
            if best_circle_small is not None:
                sx, sy, sr = best_circle_small
                # 还原坐标到原始尺寸
                ox = sx / scale_factor
                oy = sy / scale_factor
                or_ = sr / scale_factor
                best_circle_original_scale = (ox, oy, or_)
        
        # ======================================================
        # 3. 局部亮度归一化 (LAB 空间)
        # ======================================================
        img_np_normalized = img_np_original_for_processing.copy()

        if best_circle_original_scale is not None:
            x, y, r = best_circle_original_scale
            x, y, r = int(round(x)), int(round(y)), int(round(r))

            # 创建圆形的 Mask
            mask = np.zeros((orig_H, orig_W), dtype=np.uint8)
            cv2.circle(mask, (x, y), r, 255, -1)

            lab_original = cv2.cvtColor(img_np_original_for_processing, cv2.COLOR_RGB2LAB)
            l_channel_original, a_channel_original, b_channel_original = cv2.split(lab_original)

            # 计算圆内的亮度中值
            l_in_circle = l_channel_original[mask > 0]
            
            if len(l_in_circle) > 0:
                current_median_l_in_circle = np.median(l_in_circle)
                # 计算亮度平移量
                shift_amount = TARGET_MEDIAN_L - current_median_l_in_circle

                # 应用平移并截断
                l_shifted = l_channel_original.astype(np.float32) + shift_amount
                l_shifted = np.clip(l_shifted, 0, 255).astype(np.uint8)
                
                lab_normalized = cv2.merge([l_shifted, a_channel_original, b_channel_original])
                img_np_normalized = cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2RGB)
            
        img_processed_for_cropping = Image.fromarray(img_np_normalized)

        # ======================================================
        # 4. 裁剪并缩放
        # ======================================================
        cropped_img_pil = None
        
        if best_circle_original_scale is not None:
            # 成功检测到圆点，进行精确裁剪
            x, y, r = best_circle_original_scale
            x, y, r = int(round(x)), int(round(y)), int(round(r))
            
            left = max(x - r - padding, 0)
            top = max(y - r - padding, 0)
            right = min(x + r + padding, orig_W)
            bottom = min(y + r + padding, orig_H)

            # 确保裁剪框有效
            if right > left and bottom > top:
                cropped_img_pil = img_processed_for_cropping.crop((left, top, right, bottom))
            else:
                print(f"警告: 计算的裁剪框无效，将使用中心裁剪。")
        
        # 兜底逻辑：未检测到圆点或裁剪框无效，进行中心裁剪
        if cropped_img_pil is None:
            w, h = image.size 
            crop_dim = min(w, h)
            left = (w - crop_dim) // 2
            top = (h - crop_dim) // 2
            right = left + crop_dim
            bottom = top + crop_dim
            cropped_img_pil = image.crop((left, top, right, bottom))
            
        # 最终缩放到目标尺寸
        cropped_img_pil = cropped_img_pil.resize((output_size, output_size), Image.Resampling.LANCZOS)
        
        return cropped_img_pil

    except Exception as e:
        print(f"处理图像时发生错误: {e}")
        return None
        
def evaluate_model(model, data_loader, device):
    """
    在 DataLoader 上进行评估，返回预测值和关键指标 (MAE, RMSE, R2)。
    """
    model.eval()
    all_predictions = []
    all_targets = []
    
    with torch.no_grad():
        for images, labels, _, feats in data_loader:
            images, feats = images.to(device), feats.to(device)
            targets = labels.float().cpu().numpy()
            
            outputs = model(images,feats).cpu().numpy().squeeze() 
            
            all_predictions.extend(outputs)
            all_targets.extend(targets)
    
    predictions = np.array(all_predictions)
    targets = np.array(all_targets)
    
    # === 指标计算 ===
    mae = mean_absolute_error(targets, predictions)
    mse = mean_squared_error(targets, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(targets, predictions)
    
    # 返回预测值、真实值和指标字典
    return predictions, targets, {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

def setup_logger(output_dir, log_file_name="training"):
    """
    配置 Logger，将日志信息同时输出到控制台和文件。

    Args:
        output_dir (Path): 日志文件保存的目录。
        log_file_name (str): 日志文件名（不包含扩展名）。
    """
    # 确保日志目录存在
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 定义日志文件名，包含时间戳以防覆盖
    log_name = f"{log_file_name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    log_path = Path(output_dir) / log_name

    # 1. 创建 Logger
    logger = logging.getLogger('ChemRegLogger')
    logger.setLevel(logging.INFO) # 设置最低记录级别为 INFO

    # 检查是否已添加 handlers，防止重复输出
    if not logger.handlers:
        # 2. 创建 Formatter (定义日志格式)
        formatter = logging.Formatter(
            '%(asctime)s - %(levelname)s - %(message)s', 
            datefmt='%Y-%m-%d %H:%M:%S'
        )

        # 3. 创建 FileHandler (用于写入文件)
        file_handler = logging.FileHandler(log_path, mode='w') # mode='w' 覆盖旧文件
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

        # 4. 创建 StreamHandler (用于输出到控制台)
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
