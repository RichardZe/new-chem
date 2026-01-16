import os
import pandas as pd
from pathlib import Path

IMG_ROOT = "/home/bio/lhz/NewChem/data/images"
SAVE_CSV = "/home/bio/lhz/NewChem/data/labels.csv"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

records = []

for conc_dir in sorted(Path(IMG_ROOT).iterdir()):
    if not conc_dir.is_dir():
        continue
    print(f"🧩 检测到浓度文件夹: {conc_dir.name}")  # 👈 新增调试输出

    label_str = conc_dir.name
    try:
        label = float(label_str.replace("_", ".").replace("mg", ""))
    except ValueError:
        print(f"⚠️ 跳过无法解析的浓度目录: {label_str}")
        continue

    # 👇 新增：列出该文件夹下的文件
    imgs = list(conc_dir.glob("*"))
    print(f"  文件数量: {len(imgs)}")  

    for img_path in imgs:
        if img_path.suffix.lower() in IMG_EXTS:
            records.append({
                "filename": f"{label_str}/{img_path.name}",
                "concentration": label
            })

print(f"\n✅ 共找到 {len(records)} 张图片")
if len(records) > 0:
    df = pd.DataFrame(records)
    print(df.head())  # 👈 看看 df 的列名和内容
    df = df.sort_values(by="concentration").reset_index(drop=True)
    os.makedirs(Path(SAVE_CSV).parent, exist_ok=True)
    df.to_csv(SAVE_CSV, index=False)
    print(f"✅ 已生成标签文件: {SAVE_CSV}")
else:
    print("❌ 没有找到任何图片，请检查文件格式或后缀")
