深度学习框架目标检测算法如何训练天空无人机检测数据集通过训练的权重推理识别检测 无人机的识别
@[toc]

---

### **无人机检测数据集信息表**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 无人机检测数据集（UAV Detection Dataset） |
| **总图像数量** | 10,158 张 |
| **数据划分** | 已划分为训练集（train）、验证集（val）、测试集（test） |
| **图像格式** | 常见图像格式（如 `.jpg` 或 `.png`） |
| **标注格式** | YOLO 格式 `.txt` 文件（每图一标，与图片一一对应） |
| **标注内容** | 边界框坐标（归一化）、类别标签 |
| **类别标签** | `UAV`（无人机，小目标） |
| **目标类型** | 小目标检测（Small Object Detection） |
| **适用任务** | 目标检测、小目标识别、无人机监控 |
| **推荐模型** | YOLOv5/v8/v11、YOLO-SOD、Faster R-CNN with FPN、以及其他支持小目标检测的深度学习模型 |
| **使用方式** | 可直接用于训练，配合 `.yaml` 配置文件在 Ultralytics 等框架中加载 |

---

### **数据集划分情况（示例，具体比例需查看目录）**

| 子集 | 图像数量（约） | 占比 | 用途 |
|------|----------------|------|------|
| train（训练集） | ~7,100 | ~70% | 模型训练 |
| val（验证集）   | ~1,500 | ~15% | 训练过程中的性能评估 |
| test（测试集）  | ~1,558 | ~15% | 最终模型性能测试 |

> 🔹 注：具体划分数量以实际 `train.txt`、`val.txt`、`test.txt` 或目录结构为准。

---

### **数据集特点**

| 特点 | 说明 |
|------|------|
| ✅ **大规模数据** | 超过1万张图像，覆盖多样场景，提升模型泛化能力 |
| ✅ **精细标注** | 每张图像均配有 YOLO `.txt` 标注文件，标签为 `UAV` |
| ✅ **小目标检测** | 无人机在图像中占比小，适用于小目标检测算法研究 |
| ✅ **划分完整** | 已预先划分 train/val/test，便于标准评估 |
| ✅ **开箱即用** | 支持主流 YOLO 框架，配合 `.yaml` 文件可直接训练 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/2faed2e83ebc430aaabdd3a07291703d.png)

### **典型应用场景**

- 无人机反制系统中的目标识别  
- 空域安全管理与监控  
- 也可小目标检测算法 benchmark  
- 计算机视觉科研与教学  

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/077433efd4a84817954684db50899332.png)


该数据集非常适合用于无人机空中目标的自动检测与识别任务，尤其适用于小目标检测模型的开发与验证。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/26dac28a55504a06af0bf85407fed4cd.png)
= **无人机（UAV）目标检测数据集**，共 **10,158 张图像**，全部为 `.txt` YOLO 格式标注，类别为 `UAV`（单类），且已划分好 `train/val/test`，非常适合使用 **YOLOv8** 进行训练和部署。

从 **环境搭建 → 数据准备 → 模型训练 → 推理评估 → 模型导出** 全流程，实现高精度无人机空中目标检测。

---

## 🚀 一、环境搭建（CUDA + Anaconda + Python + 依赖）

### 1. 检查 CUDA 驱动

```bash
nvidia-smi
```

- 确保显示 GPU 信息（如 RTX 3090/4090/A6000）
- 推荐 CUDA 版本：11.8 或 12.1

---

### 2. 安装 Anaconda

下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)

---

### 3. 创建 Python 虚拟环境

```bash
# 创建环境
conda create -n uav_detection python=3.9

# 激活环境
conda activate uav_detection
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（以 CUDA 11.8 为例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics

# 安装其他工具
pip install opencv-python numpy matplotlib scikit-learn tqdm pillow
```

✅ 验证安装：

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # 应输出 True
```

---

## 📂 二、数据集结构（你已划分好）

```
uav_dataset/
├── images/
│   ├── train/        # 7000 张（示例）
│   ├── val/          # 2000 张
│   └── test/         # 1158 张
├── labels/
│   ├── train/        # 对应 .txt
│   ├── val/
│   └── test/
├── data.yaml         # 配置文件（需创建）
```

---

## 📄 三、创建 `data.yaml` 文件

```yaml
# data.yaml
train: uav_dataset/images/train
val: uav_dataset/images/val
test: uav_dataset/images/test

nc: 1
names: ['UAV']
```

> ✅ `nc: 1` 表示单类别检测（只有无人机）  
> ✅ 文件路径根据你的实际路径调整

---

## 🚀 四、训练代码（`train.py`）—— 专为小目标优化

```python
# train.py
from ultralytics import YOLO

def train_uav_model():
    # 加载官方预训练模型（推荐使用 yolov8m / yolov8l / yolov8x）
    # 小目标建议使用更大模型或更高分辨率
    model = YOLO('yolov8l.pt')  # 可换为 'yolov8x.pt' 获取更高精度

    # 开始训练
    results = model.train(
        data='data.yaml',              # 指向你的 data.yaml
        epochs=200,                    # 小目标需更多轮次
        imgsz=640,                     # 可尝试 1280 提升小目标检测能力
        batch=16,                      # 根据显存调整（24G 显存可用 32）
        name='uav_detect_yolov8l_640',
        project='runs/uav',
        device=0,                      # 使用 GPU
        workers=4,
        optimizer='AdamW',
        lr0=0.001,
        patience=30,                   # 早停：30 轮无提升则停止
        augment=True,                  # 启用 Mosaic、HSV、MixUp、Copy-Paste 增强
        mosaic=1.0,                    # 强化 Mosaic 增强
        mixup=0.2,
        copy_paste=0.3,                # 对小目标非常有效
        close_mosaic=20,               # 最后20轮关闭 Mosaic
        cache='disk',                  # 缓存图像到磁盘加速训练
        single_cls=False,
        fraction=1.0                   # 使用全部数据
    )
    print("✅ 训练完成！")
    return results

if __name__ == "__main__":
    train_uav_model()
```

> 📌 模型保存路径：`runs/uav/uav_detect_yolov8l_640/weights/best.pt`

---

## 🔍 五、推理与预测代码（`infer.py`）

```python
# infer.py
from ultralytics import YOLO
import cv2

def predict_image(model_path, image_path, conf=0.4, imgsz=640):
    """
    单张图像预测
    """
    model = YOLO(model_path)
    results = model(image_path, conf=conf, imgsz=imgsz)

    for r in results:
        im_array = r.plot()  # 绘制边界框和标签
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        cv2.imshow('UAV Detection', im)
        cv2.waitKey(0)
        cv2.imwrite('result_uav.jpg', im)
    return results

def predict_video(model_path, video_path=0, conf=0.4, imgsz=640):
    """
    视频流检测（可用于无人机监控摄像头）
    """
    model = YOLO(model_path)
    cap = cv2.VideoCapture(video_path)  # 0 表示本地摄像头

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame, conf=conf, imgsz=imgsz)
        annotated_frame = results[0].plot()
        cv2.imshow('UAV Detection - Live', annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    model_path = 'runs/uav/uav_detect_yolov8l_640/weights/best.pt'
    
    # 图像预测
    predict_image(model_path, 'test.jpg')

    # 视频预测（摄像头或视频文件）
    # predict_video(model_path, 'video.mp4')  # 或 0 调用摄像头
```

---

## 📊 六、评估代码（`evaluate.py`）

```python
# evaluate.py
from ultralytics import YOLO

def evaluate_model():
    model = YOLO('runs/uav/uav_detect_yolov8l_640/weights/best.pt')

    metrics = model.val(
        data='data.yaml',
        split='val',
        batch=16,
        imgsz=640,
        device=0,
        save_json=True,      # 生成 COCO 格式结果
        conf=0.001           # 用于 mAP 计算
    )

    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")
    print(f"F1-score: {metrics.box.f1.mean():.4f}")

    return metrics

if __name__ == "__main__":
    evaluate_model()
```

---

## 🏁 七、主函数整合（`main.py`）

```python
# main.py
import os

def main():
    print("🚁 无人机（UAV）检测系统启动...")

    # 1. 训练
    print("🏋️ 正在训练模型...")
    os.system("python train.py")

    # 2. 评估
    print("📊 正在评估模型...")
    os.system("python evaluate.py")

    # 3. 推理测试
    print("🔍 正在进行图像推理测试...")
    os.system("python infer.py")

    print("✅ 全流程完成！")

if __name__ == "__main__":
    main()
```

---

## 📦 项目目录结构建议

```
uav_detection_project/
├── uav_dataset/
│   ├── images/           # train/val/test
│   ├── labels/           # .txt 标签
│   └── data.yaml
├── train.py
├── infer.py
├── evaluate.py
├── main.py
└── runs/                 # 训练输出（自动生成）
```

---


