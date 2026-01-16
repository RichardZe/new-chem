from flask import Flask, request, Response, jsonify, send_file, send_from_directory
import numpy as np
import json
import cv2
import os
import io
import torch
import base64
import imghdr  # 用于检测图片格式
import time
from PIL import Image
from typing import Optional, Union
from pathlib import Path
from utils import crop_circle_region
from predict import predict_single 
app = Flask(__name__)

# 存储裁剪后的图片的目录
UPLOAD_FOLDER = "/home/bio/lhz/NewChem/data/cropped_images"
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# --- 路由定义 ---
@app.route("/")
def hello_world():
    return "Hello World!"
    
# 允许访问静态文件 (裁剪后的图片)
@app.route('/data/cropped_images/<filename>')
def get_cropped_image(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

# 裁剪接口
@app.route("/api/cropped", methods=["POST"])
def crop():
    file = request.data
    # print(f"len: {len(file)}")
    
    file_bytes = np.frombuffer(file, np.uint8)
    # 将文件流解码为 OpenCV NumPy 数组 (BGR 格式)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if image is None:
        return Response(
            json.dumps({"error": "Invalid image file"}), 
            mimetype="application/json"
        )
    
    # 直接调用定义的本地函数
    cropped_image = crop_circle_region(image)
    
    if cropped_image is None:
        return Response(
            json.dumps({"error": "Processing failed: Could not detect circle or crop image"}), 
            mimetype="application/json", 
            status=500
        )

    # 生成唯一文件名
    filename = f"cropped_{np.random.randint(100000, 999999)}.jpg"
    file_path = os.path.join(UPLOAD_FOLDER, filename)
    print(f"Saving cropped image to: {file_path}")
    
    # 【关键修改】使用 PIL 的 .save() 方法保存
    try:
        cropped_image.save(file_path)
    except Exception as e:
        print(f"Save failed: {e}")
        return Response(
            json.dumps({"error": f"Failed to save image: {str(e)}"}), 
            mimetype="application/json", 
            status=500
        )

    # 返回图片 URL (请根据实际部署 IP 修改)
    image_url = f"https://10wink5783360.vicp.fun/data/cropped_images/{filename}"
    # image_url = f"http://10.26.5.210:5000/data/cropped_images/{filename}"
    return jsonify({"image_url": image_url})

    


# 预测接口
@app.route("/api/predict", methods=["POST"])
def pre():
    # 获取上传的图片文件
    file = request.data
    print(f"len: {len(file)}")
    # 读取文件流并转换为 numpy 数组
    file_bytes = np.frombuffer(file, np.uint8)

    # 读取文件流并转换为 numpy 数组
    # file_bytes = np.frombuffer(file_bytes, np.uint8)

    # 使用 OpenCV 读取图像
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # 检查是否成功读取
    if image is None:
        return Response(
            json.dumps({"error": "Invalid image file"}), mimetype="application/json"
        )
    output = predict_single(image=image)

    print(image.shape)  # 这里可以打印图像尺寸检查
    print(output)
    result = {"value": output}
    return Response(json.dumps(result), mimetype="application/json")





if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
