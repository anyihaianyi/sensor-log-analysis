from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[3] 
model = YOLO(ROOT / "weights/yolo11n.pt")
r = model(ROOT / "data/samples/my_photo.jpg", device=0, verbose=False)[0]

im = Image.open(ROOT / "data/samples/my_photo.jpg").convert("RGB")
W, H = im.size                                   # ← 和 r.orig_shape 是什么关系？ ———— im.size 是 PIL 库的习惯，返回 (宽度 W, 高度 H)，而 r.orig_shape 是 YOLO 的习惯，返回 (高度 H , 宽度 W)
draw = ImageDraw.Draw(im)

# 4096 宽的图上画 2 px 的线等于没画，线宽要跟着图的大小走
line = max(3, W // 300)                          # ← 为什么除以 300？ ———— 为了让线条粗细“自适应”图片大小
font = ImageFont.load_default(size=line * 7)     # ← 不加这行，标签会小到看不见 ———— PIL 的默认字体如果不指定大小，通常只有 10 像素左右
print(f"图 {W}x{H}，线宽 {line}")


for b in r.boxes:
    x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]     # ← 为什么可以一个个 float()？ ———— b.xyxy是一个torch张量，float可以直接把这种“只包含一个数字的 Tensor”转换成普通的 Python 浮点数
    name = r.names[int(b.cls[0])]
    conf = float(b.conf[0])
    label = f"{name} {conf:.2f}"
    bb = draw.textbbox((0, 0), label, font=font)      # 量出文字占多大
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad = line // 2
    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=line)
    # 1) 先铺底（尺寸跟着文字走，不写死）
    draw.rectangle([x1, y1, x1 + tw + 2 * pad, y1 + th + 2 * pad], fill=(255, 0, 0))
    # 2) 再写白字（顺序反了，字就被自己盖住）
    draw.text((x1 + pad - bb[0], y1 + pad - bb[1]), label, fill=(255, 255, 255), font=font)

im.save(ROOT / "figs/w7_first_box.jpg", quality=88)     # ← 为什么用 quality=88？ ———— 能在几乎不损失肉眼可见画质的前提下，大幅度减小文件体积，节省硬盘空间。这是一个兼顾“画质”与“存储”的最佳实践
print("已保存 figs/w7_first_box.jpg")

r2 = model(ROOT / "data/samples/my_photo.jpg", device=0, verbose=False)[0]
arr = r2.plot()                      # 返回 BGR 顺序的 numpy 数组
"""
plot() 是 YOLO 结果对象内置的方法。当你调用它时，它在底层自动帮你完成了你之前手动写的所有事情：
1.自动读取原始图片。
2.自动遍历所有的 boxes。
3.自动为每个类别分配不同的好看颜色（比如人是红色，车是蓝色，狗是绿色），而不是像你之前那样全部写死为红色 (255, 0, 0)。
4.自动计算适合当前图片分辨率的线宽和字体大小。
5.自动把类别名称和置信度画在框的上方。
"""
print("plot 返回的形状：", arr.shape)   # (3072, 4096, 3)
Image.fromarray(arr[..., ::-1]).save(ROOT / "figs/w7_first_box_plot.jpg")