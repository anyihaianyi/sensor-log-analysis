import time
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3] 
MODEL = ROOT / "weights/yolo11n.pt"
PHOTO = ROOT / "data/samples/my_photo.jpg"

t0 = time.perf_counter()
model = YOLO(MODEL)                    # ← 这行做了什么？ ———— 把“训练好的模型”拿进来，并装进内存里。
print(f"加载模型：{time.perf_counter() - t0:.2f} 秒")

t0 = time.perf_counter()
results = model(PHOTO, device=0, verbose=False)   # ← device=0 和 "cpu" 有什么区别？ ———— 前者是电脑里的零号显卡便于做神经网络，后者是电脑的主脑逻辑控制强
# verbose=False不打印日志
print(f"第一次推理：{time.perf_counter() - t0:.2f} 秒")
print(f"返回类型：{type(results)}，长度：{len(results)}")   # ← 为什么是 list？ ———— YOLO可以传不止一张照片，用列表来分开

r = results[0]                          # ← 为什么要有这一步？ ———— 拿出第一张照片

print(f"\n原图尺寸：{r.orig_shape}")      # (3072, 4096)
print(f"框的数量：{len(r.boxes)}")
print(f"boxes.data 形状：{r.boxes.data.shape}")   # ← 6 列分别是什么？ ———— xmin, xmax, ymin, ymax, confidence, class

for b in r.boxes:
    name = r.names[int(b.cls[0])]                    # ← 为什么 cls 要转 int？ ———— r.names是一个Python字典，里面的Key必须要用纯正的整数int
    print(f"  {name:12s} conf={float(b.conf[0]):.3f}  xyxy={[round(float(v), 1) for v in b.xyxy[0]]}")

print(f"\n耗时拆解：{r.speed}")

t0 = time.perf_counter()
model(PHOTO, device=0, verbose=False)
print(f"第二次推理：{time.perf_counter() - t0:.3f} 秒   ← 和第一次差多少？")