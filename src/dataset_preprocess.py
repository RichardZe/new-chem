# 文件: src/dataset_preprocess.py

import torch
from torch.utils.data import Dataset
from PIL import Image
import pandas as pd
import cv2
import numpy as np
from torchvision import transforms
from pathlib import Path
from tqdm import tqdm


class ConcentrationDataset(Dataset):
    """
    自动裁剪图像中圆点有效区域并统一尺寸，支持内存缓存。
    """
    def __init__(self, csv_path, img_root, transform=None, output_size=128, padding=10, cache_in_memory=True):
        self.data = pd.read_csv(csv_path)
        self.img_root = Path(img_root)
        self.transform = transform
        self.output_size = output_size
        self.padding = padding
        self.cache_in_memory = cache_in_memory  # ✅ 必须保存这个参数
        self.labels = torch.tensor(self.data['concentration'].values, dtype=torch.float32)
        # 设定目标中值亮度，这是所有裁剪圆点区域最终要对齐的亮度基准
        self.TARGET_MEDIAN_L = 100.0 #128.0

       
        # 存储预处理后的图片和特征元组
        # 确保 cached_data 能够存储 (image_tensor, features_dict)
        self.cached_data = [] # 将 cached_images 改名为 cached_data 以避免混淆
        self._to_tensor = transforms.ToTensor()

        if self.cache_in_memory:
            print("--- 正在将所有图像和特征加载到内存中 (In-Memory Caching)... ---")
            for index in tqdm(range(len(self.data)), desc="Caching Data"):
                row = self.data.iloc[index]
                img_path = self.img_root / row['filename']
                
                # 初始化为默认值，以防处理失败
                current_image_tensor = torch.zeros(3, output_size, output_size, dtype=torch.float32)
                current_features = {}

                try:
                    image = Image.open(img_path).convert("RGB")
                    # ✅ 修正：正确解包 crop_circle_region 的返回值
                    cropped_image_pil, extracted_features = self.crop_circle_region(image)
                    
                    if cropped_image_pil is None:
                        print(f"警告 (缓存预加载): 图像 {img_path.name} 无法裁剪。")
                        # current_image_tensor 保持为全黑或全白，features 保持 {}
                    else:
                        current_image_tensor = self._to_tensor(cropped_image_pil)
                        current_features = extracted_features # 赋值提取到的特征
                        
                    # ⚠️ 修正：将 (image_tensor, features_dict) 元组存入缓存
                    self.cached_data.append((current_image_tensor, current_features))

                except Exception as e:
                    print(f"Error processing image {img_path}: {e}. Skipping and using default data.")
                    # 错误时，仍将默认的 (全黑Tensor, 空字典) 存入缓存
                    self.cached_data.append((current_image_tensor, current_features)) 
            
            print(f"--- 成功缓存 {len(self.cached_data)}/{len(self.data)} 个样本数据到内存。 ---")

    def __len__(self):
        """返回数据集中样本数量"""
        return len(self.data)

    def __getitem__(self, idx):
        # 1️⃣ 获取图像和特征
        image_tensor = None # 初始化
        features = {} # 初始化

        if self.cache_in_memory and len(self.cached_data) > 0: # 使用 cached_data
            # ✅ 修正：从缓存中解包出图像张量和特征字典
            image_tensor, features = self.cached_data[idx]
            # print(f"--- 从缓存加载索引 {idx} ---")
        else:
            row = self.data.iloc[idx]
            filename = row['filename'] # 获取文件名用于警告
            img_path = self.img_root / filename # 使用 Path 对象构建路径
            
            original_image = Image.open(img_path).convert("RGB")
            
            # 正确解包 crop_circle_region 的返回值
            cropped_image_pil, extracted_features = self.crop_circle_region(original_image)
            
            # 确保裁剪图像不为 None
            if cropped_image_pil is None:
                print(f"警告: 图像 {filename} 无法裁剪，返回一个全黑或全白的默认图像")
                cropped_image_pil = Image.new("RGB", (self.output_size, self.output_size), (0, 0, 0))
                # 此时 extracted_features 可能仍是空字典，这是合理的

            # 将 PIL 图像转换为 Tensor
            image_tensor = self._to_tensor(cropped_image_pil)
            features = extracted_features # ✅ 修正：将提取到的特征赋值给外层的 features 变量
            
            # 如果 cache_in_memory 在 __init__ 中为 False，但你希望在 __getitem__ 中按需缓存，
            # 可以在这里添加：
            # if self.cache_in_memory: # 假设这个条件在 __init__ 中设置为 True
            #     self.cached_data[idx] = (image_tensor, features)


        # 2️⃣ 应用标准化 (如果有)
        if self.transform:
            image_tensor = self.transform(image_tensor)

        # 3️⃣ 获取标签 & 文件名
        label = self.labels[idx]
        filename = self.data.iloc[idx]['filename'] # 确保 filename 再次获取
        feat_vector = torch.tensor(list(features.values()), dtype=torch.float32)
        # 4️⃣ 返回最终结果
        return image_tensor, label, filename, feat_vector
        
    def extract_color_statistics(self, cropped_img_np):
        """
        从裁剪并归一化后的图像中提取颜色统计特征。
        输入: cropped_img_np - 裁剪并归一化后的 NumPy 图像数组 (RGB)。
        输出: 一个包含各种颜色统计特征的列表或字典。
        """
        
        # 转换为 LAB 空间
        lab_img = cv2.cvtColor(cropped_img_np, cv2.COLOR_RGB2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab_img)

        # 转换为 HSV 空间 (对于颜色饱和度可能有用)
        hsv_img = cv2.cvtColor(cropped_img_np, cv2.COLOR_RGB2HSV)
        h_channel, s_channel, v_channel = cv2.split(hsv_img)

        # 转换为灰度图 (亮度信息)
        gray_img = cv2.cvtColor(cropped_img_np, cv2.COLOR_RGB2GRAY)

        features = {}

        # ----------------- RGB 统计 -----------------
        # 注意：这里我们取的是整个裁剪区域的统计
        # 如果你只想取中心小区域，需要在这里进一步创建mask
        
        # 均值
        features['R_mean'] = np.mean(cropped_img_np[:, :, 0])
        # features['G_mean'] = np.mean(cropped_img_np[:, :, 1])
        features['B_mean'] = np.mean(cropped_img_np[:, :, 2])
        
        # 标准差 (衡量颜色均匀性)
        features['R_std'] = np.std(cropped_img_np[:, :, 0])
        # features['G_std'] = np.std(cropped_img_np[:, :, 1])
        # features['B_std'] = np.std(cropped_img_np[:, :, 2])

        # ----------------- LAB 统计 -----------------
        # features['L_mean'] = np.mean(l_channel)
        # features['A_mean'] = np.mean(a_channel)
        # features['B_mean'] = np.mean(b_channel)

        # features['L_std'] = np.std(l_channel)
        # features['A_std'] = np.std(a_channel)
        # features['B_std'] = np.std(b_channel)
        
        # L 通道的中值 (已在归一化中用到，但作为特征也可能有用)
        # features['L_median'] = np.median(l_channel)


        # ----------------- HSV 统计 -----------------
        # H (Hue) 色相：对于纯色变化可能不敏感或跳变
        # S (Saturation) 饱和度：在颜色饱和时可能有用
        # V (Value) 明度：与 L 通道类似，但计算方式不同
        
        features['H_mean'] = np.mean(h_channel)
        features['S_mean'] = np.mean(s_channel)
        # features['V_mean'] = np.mean(v_channel)
        
        features['H_std'] = np.std(h_channel)
        features['S_std'] = np.std(s_channel)
        # features['V_std'] = np.std(v_channel)

        # ----------------- 颜色比率 (可能对高浓度饱和有帮助) -----------------
        # 防止除以零
        sum_rgb = (cropped_img_np[:, :, 0] + cropped_img_np[:, :, 1] + cropped_img_np[:, :, 2])
        sum_rgb[sum_rgb == 0] = 1 # 避免除以零

        features['R_ratio_mean'] = np.mean(cropped_img_np[:, :, 0] / sum_rgb)
        # features['G_ratio_mean'] = np.mean(cropped_img_np[:, :, 1] / sum_rgb)
        # features['B_ratio_mean'] = np.mean(cropped_img_np[:, :, 2] / sum_rgb)
        
        # features['RG_diff_mean'] = np.mean(cropped_img_np[:, :, 0] - cropped_img_np[:, :, 1])
        # features['RB_diff_mean'] = np.mean(cropped_img_np[:, :, 0] - cropped_img_np[:, :, 2])
        # features['GB_diff_mean'] = np.mean(cropped_img_np[:, :, 0] - cropped_img_np[:, :, 2])


        return features


    def crop_circle_region(self, img):
        """
        【极速版V2】优化：先检测，再进行局部亮度归一化，最后裁剪并提取特征。
        核心策略：降采样检测 + 坐标还原 + 基于检测到的圆点区域进行LAB亮度中值对齐。
        返回: 裁剪并归一化后的PIL图像 和 提取的特征字典。
        """
        print("--- 开始处理 (极速版V2 - 局部亮度归一化与特征提取) ---")
        
        orig_W, orig_H = img.size
        print(f"原始图像尺寸: {orig_W}x{orig_H}")

        img_np_original_for_processing = np.array(img) 

        # ======================================================
        # 1. 霍夫检测 (略...与之前代码相同)
        # ======================================================
        print("Step 1 & 2 & 3: 执行霍夫检测和坐标还原...")
        
        DETECTION_TARGET_DIM = 1024 
        scale_factor = 1.0
        max_dim = max(orig_W, orig_H)
        
        gray_full_original = cv2.cvtColor(img_np_original_for_processing, cv2.COLOR_RGB2GRAY)
        detection_gray = gray_full_original
        
        if max_dim > DETECTION_TARGET_DIM:
            scale_factor = DETECTION_TARGET_DIM / max_dim
            new_W = int(orig_W * scale_factor)
            new_H = int(orig_H * scale_factor)
            detection_gray = cv2.resize(gray_full_original, (new_W, new_H), interpolation=cv2.INTER_AREA)
            # print(f"  -> 为加速检测，图像已缩小至: {new_W}x{new_H} (缩放因子: {scale_factor:.4f})")
        
        gray_blur_small = cv2.GaussianBlur(detection_gray, (9, 9), 2)
        small_H, small_W = gray_blur_small.shape
        small_center = np.array([small_W / 2, small_H / 2])

        hough_dp = 2.0  
        hough_param2 = 40 # 根据实际效果调整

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

            for (sx, sy, sr) in circles_found:
                dist_to_center = np.linalg.norm(np.array([sx, sy]) - small_center)
                score = -dist_to_center 
                
                if score > best_score:
                    best_score = score
                    best_circle_small = (sx, sy, sr)
            
            if best_circle_small is not None:
                sx, sy, sr = best_circle_small
                ox = sx / scale_factor 
                oy = sy / scale_factor 
                or_ = sr / scale_factor 
                best_circle_original_scale = (ox, oy, or_)
                # print(f"Step 3: 坐标还原成功。大图中心: ({ox:.1f}, {oy:.1f}), 半径: {or_:.1f}")

    
            
        # ======================================================
        # 4. 局部亮度归一化 (基于检测到的圆点区域)
        # ======================================================
        img_np_normalized = img_np_original_for_processing.copy() 

        if best_circle_original_scale is not None:
            # print("Step 4: 执行局部亮度归一化 (基于检测到的圆点区域)...")
            x, y, r = best_circle_original_scale
            x, y, r = int(round(x)), int(round(y)), int(round(r))

            mask = np.zeros((orig_H, orig_W), dtype=np.uint8)
            cv2.circle(mask, (x, y), r, 255, -1) 

            lab_original = cv2.cvtColor(img_np_original_for_processing, cv2.COLOR_RGB2LAB)
            l_channel_original, a_channel_original, b_channel_original = cv2.split(lab_original)

            l_in_circle = l_channel_original[mask > 0]
            
            if len(l_in_circle) > 0:
                current_median_l_in_circle = np.median(l_in_circle)
                shift_amount = self.TARGET_MEDIAN_L - current_median_l_in_circle

                l_shifted = l_channel_original.astype(np.float32) + shift_amount
                l_shifted = np.clip(l_shifted, 0, 255).astype(np.uint8)
                
                # print(f"  -> 圆点区域原始亮度中值: {current_median_l_in_circle:.1f}, 目标: {self.TARGET_MEDIAN_L}, L通道平移量: {shift_amount:+.1f}")

                lab_normalized = cv2.merge([l_shifted, a_channel_original, b_channel_original])
                img_np_normalized = cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2RGB)
            else:
                print("  -> 警告: 圆点区域内无像素，无法计算中值。跳过亮度归一化。")
        else:
            print("Step 4: 未检测到圆点，跳过局部亮度归一化。")

        img_processed_for_cropping = Image.fromarray(img_np_normalized)

        # ======================================================
        # 5. 裁剪
        # ======================================================
        cropped_img_pil = None
        if best_circle_original_scale is not None:
            # print("Step 5: 在归一化后的图像上执行高精度裁剪...")
            x, y, r = best_circle_original_scale
            x, y, r = int(round(x)), int(round(y)), int(round(r))
            
            left = max(x - r - self.padding, 0)
            top = max(y - r - self.padding, 0)
            right = min(x + r + self.padding, orig_W)
            bottom = min(y + r + self.padding, orig_H)

            cropped_img_pil = img_processed_for_cropping.crop((left, top, right, bottom))
            cropped_img_pil = cropped_img_pil.resize((self.output_size, self.output_size), Image.Resampling.LANCZOS)
            # print("--- 完成裁剪 ---")
        else:
            print("Step 5: 未检测到圆点，进行兜底中心裁剪。")
            w, h = img.size 
            left = (w - self.output_size) // 2
            top = (h - self.output_size) // 2
            left = max(0, left)
            top = max(0, top)
            cropped_img_pil = img.crop((left, top, left + self.output_size, top + self.output_size))


        # ======================================================
        # 6. 【NEW STEP】提取颜色统计特征
        # ======================================================
        print("Step 6: 提取颜色统计特征...")
        if cropped_img_pil is not None:
            cropped_img_np = np.array(cropped_img_pil)
            features = self.extract_color_statistics(cropped_img_np)
            print("--- 完成 (极速霍夫 + 局部归一化 + 特征提取) ---")
            return cropped_img_pil, features # 返回裁剪图像和特征
        else:
            print("--- 警告: 无法裁剪图像，未提取特征。 ---")
            return None, {} # 返回空图像和空特征
    # def crop_circle_region(self, img):
    #     """
    #     【极速版V2】优化：先检测，再进行局部亮度归一化，最后裁剪。
    #     核心策略：降采样检测 + 坐标还原 + 基于检测到的圆点区域进行LAB亮度中值对齐。
    #     """
    #     print("--- 开始处理 (极速版V2 - 局部亮度归一化) ---")
        
    #     # 记录原始图片尺寸
    #     orig_W, orig_H = img.size
    #     print(f"原始图像尺寸: {orig_W}x{orig_H}")

    #     # 备份原始图像的NumPy数组形式，后续亮度归一化会基于此
    #     img_np_original_for_processing = np.array(img) 

    #     # ======================================================
    #     # 1. 【核心优化】降采样准备 (用于霍夫检测)
    #     # ======================================================
    #     print("Step 1: 准备霍夫检测 (降采样)...")
        
    #     DETECTION_TARGET_DIM = 1024 
    #     scale_factor = 1.0
    #     max_dim = max(orig_W, orig_H)
        
    #     # 将原始图像转换为灰度图用于检测，此时不进行亮度归一化
    #     gray_full_original = cv2.cvtColor(img_np_original_for_processing, cv2.COLOR_RGB2GRAY)
    #     detection_gray = gray_full_original
        
    #     if max_dim > DETECTION_TARGET_DIM:
    #         scale_factor = DETECTION_TARGET_DIM / max_dim
    #         new_W = int(orig_W * scale_factor)
    #         new_H = int(orig_H * scale_factor)
    #         detection_gray = cv2.resize(gray_full_original, (new_W, new_H), interpolation=cv2.INTER_AREA)
    #         print(f"  -> 为加速检测，图像已缩小至: {new_W}x{new_H} (缩放因子: {scale_factor:.4f})")
        
    #     gray_blur_small = cv2.GaussianBlur(detection_gray, (9, 9), 2)
    #     small_H, small_W = gray_blur_small.shape
    #     small_center = np.array([small_W / 2, small_H / 2])

    #     # ======================================================
    #     # 2. 霍夫圆检测 (在小图上运行)
    #     # ======================================================
    #     print(f"Step 2: 执行霍夫圆检测 (在 {small_W}x{small_H} 图像上)...")
        
    #     hough_dp = 2.0  
    #     hough_param2 = 40

    #     circles = cv2.HoughCircles(
    #         gray_blur_small,
    #         cv2.HOUGH_GRADIENT,
    #         dp=hough_dp,  
    #         minDist=small_H / 5,
    #         param1=100,
    #         param2=hough_param2, 
    #         minRadius=int(20 * scale_factor),
    #         maxRadius=min(small_H, small_W) // 2,
    #     )

    #     best_circle_original_scale = None

    #     if circles is not None:
    #         circles_found = circles[0]
    #         num_circles = len(circles_found)
    #         print(f"  -> 小图上检测到 {num_circles} 个圆。")

    #         best_score = -float('inf') 
    #         best_circle_small = None

    #         for (sx, sy, sr) in circles_found:
    #             dist_to_center = np.linalg.norm(np.array([sx, sy]) - small_center)
    #             score = -dist_to_center 
                
    #             if score > best_score:
    #                 best_score = score
    #                 best_circle_small = (sx, sy, sr)
            
    #         if best_circle_small is not None:
    #             # ======================================================
    #             # 3. 坐标还原到原始大图
    #             # ======================================================
    #             sx, sy, sr = best_circle_small
    #             ox = sx / scale_factor 
    #             oy = sy / scale_factor 
    #             or_ = sr / scale_factor 
    #             best_circle_original_scale = (ox, oy, or_)
    #             print(f"Step 3: 坐标还原成功。大图中心: ({ox:.1f}, {oy:.1f}), 半径: {or_:.1f}")

    #     # ======================================================
    #     # 4. 【NEW STEP】局部亮度归一化 (基于检测到的圆点区域)
    #     # ======================================================
    #     img_np_normalized = img_np_original_for_processing.copy() # 在副本上进行操作

    #     if best_circle_original_scale is not None:
    #         print("Step 4: 执行局部亮度归一化 (基于检测到的圆点区域)...")
    #         x, y, r = best_circle_original_scale
    #         x, y, r = int(round(x)), int(round(y)), int(round(r))

    #         # 创建一个只包含圆点区域的掩膜
    #         mask = np.zeros((orig_H, orig_W), dtype=np.uint8)
    #         cv2.circle(mask, (x, y), r, 255, -1) # 在掩膜上画一个填充的圆

    #         # 将原始图像转换为 LAB 空间
    #         lab_original = cv2.cvtColor(img_np_original_for_processing, cv2.COLOR_RGB2LAB)
    #         l_channel_original, a_channel_original, b_channel_original = cv2.split(lab_original)

    #         # 提取圆点区域的 L 通道值
    #         l_in_circle = l_channel_original[mask > 0]
            
    #         if len(l_in_circle) > 0:
    #             current_median_l_in_circle = np.median(l_in_circle)
    #             shift_amount = self.TARGET_MEDIAN_L - current_median_l_in_circle

    #             # 对整个 L 通道进行平移，但平移量是根据圆点区域计算的
    #             l_shifted = l_channel_original.astype(np.float32) + shift_amount
    #             l_shifted = np.clip(l_shifted, 0, 255).astype(np.uint8)
                
    #             print(f"  -> 圆点区域原始亮度中值: {current_median_l_in_circle:.1f}, 目标: {self.TARGET_MEDIAN_L}, L通道平移量: {shift_amount:+.1f}")

    #             # 合并通道并转回 RGB
    #             lab_normalized = cv2.merge([l_shifted, a_channel_original, b_channel_original])
    #             img_np_normalized = cv2.cvtColor(lab_normalized, cv2.COLOR_LAB2RGB)
    #         else:
    #             print("  -> 警告: 圆点区域内无像素，无法计算中值。跳过亮度归一化。")
    #     else:
    #         print("Step 4: 未检测到圆点，跳过局部亮度归一化。")

    #     # 将归一化后的 NumPy 数组转回 PIL Image 对象，用于最终裁剪
    #     img_processed_for_cropping = Image.fromarray(img_np_normalized)

    #     # ======================================================
    #     # 5. 裁剪 (在归一化后的图像上进行高质量裁剪)
    #     # ======================================================
    #     if best_circle_original_scale is not None:
    #         print("Step 5: 在归一化后的图像上执行高精度裁剪...")
    #         x, y, r = best_circle_original_scale
    #         x, y, r = int(round(x)), int(round(y)), int(round(r))
            
    #         left = max(x - r - self.padding, 0)
    #         top = max(y - r - self.padding, 0)
    #         right = min(x + r + self.padding, orig_W)
    #         bottom = min(y + r + self.padding, orig_H)

    #         cropped = img_processed_for_cropping.crop((left, top, right, bottom))
    #         cropped = cropped.resize((self.output_size, self.output_size), Image.Resampling.LANCZOS)
    #         print("--- 完成 (极速霍夫 + 局部归一化路径) ---")
    #         return cropped

    #     # ======================================================
    #     # 6. 兜底方案 (霍夫圆检测失败时)
    #     # ======================================================
    #     print("Step 6: 霍夫未找到合适结果，进入兜底方案...")
    #     print("兜底简化：直接对亮度未归一化的原始图像进行中心裁剪。")
        
    #     # 在兜底方案中，由于没有检测到圆点，我们无法进行局部亮度归一化。
    #     # 因此，这里直接对最原始的输入图像进行中心裁剪。
    #     w, h = img.size 
    #     left = (w - self.output_size) // 2
    #     top = (h - self.output_size) // 2
    #     left = max(0, left)
    #     top = max(0, top)
    #     return img.crop((left, top, left + self.output_size, top + self.output_size))
    
    # def crop_circle_region(self, img):
    #     """
    #     使用 R 通道 + 自适应阈值 + 最大连通区域，稳定裁剪圆点区域
    #     """
    #     img_np = np.array(img)
    
    #     # 1. 获取 R 通道
    #     R = img_np[:, :, 0]
    
    #     # 2. 高斯模糊，减少噪声
    #     R_blur = cv2.GaussianBlur(R, (7, 7), 0)
    
    #     # 3. 自动阈值（适应曝光差异）
    #     # Otsu 自动找最佳分割点
    #     _, thresh = cv2.threshold(R_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    #     # 4. 形态学闭运算（让圆点区域更完整）
    #     kernel = np.ones((7, 7), np.uint8)
    #     thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    #     # 5. 找轮廓
    #     contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    #     if len(contours) == 0:
    #         # fallback: 返回中心区域
    #         w, h = img.size
    #         left = (w - self.output_size) // 2
    #         top = (h - self.output_size) // 2
    #         return img.crop((left, top, left + self.output_size, top + self.output_size))
    
    #     # 6. 选最大轮廓
    #     c = max(contours, key=cv2.contourArea)
    
    #     # 7. 找包围圆
    #     (x, y), radius = cv2.minEnclosingCircle(c)
    #     x, y, radius = int(x), int(y), int(radius)
    
    #     # 8. 带 padding 裁剪
    #     left = max(x - radius - self.padding, 0)
    #     top = max(y - radius - self.padding, 0)
    #     right = min(x + radius + self.padding, img.width)
    #     bottom = min(y + radius + self.padding, img.height)
    
    #     cropped = img.crop((left, top, right, bottom))
    #     cropped = cropped.resize((self.output_size, self.output_size))
        
    #     return cropped
    
    
