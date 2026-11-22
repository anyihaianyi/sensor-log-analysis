import os
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt 

# 路径：从脚本自身位置往上推两级（vision → learn → 仓库根）
BASE_DIR = Path(__file__).resolve().parents[2]
IMG_PATH = os.path.join(BASE_DIR, "data", "samples", "my_photo.jpg")

img = Image.open(IMG_PATH).convert("RGB")
arr = np.array(img)

# 1) 三件套：形状、类型、范围
print("shape :", arr.shape)       # (H, W, 3)
print("dtype :", arr.dtype)       # uint8
print("min/max:", arr.min(), arr.max())   # 0 255

# 2) H 和 W 谁是谁？用事实证明，别背
print("行数 =", arr.shape[0], " 列数 =", arr.shape[1])
#    然后：把 arr 按行切一半、按列切一半，各存一张图，看哪张是"上下切"、哪张是"左右切"
#    （这就是 arr[:H//2] 和 arr[:, :W//2] 的区别）

H, W = arr.shape[:2]

cut_rows = arr[: H // 2, :, :]     # 只动第 0 维 = 行 → 沿着高度切
cut_cols = arr[:, : W // 2, :]     # 只动第 1 维 = 列 → 沿着宽度切

print("cut_rows:", cut_rows.shape)
print("cut_cols:", cut_cols.shape)

FIG_DIR = BASE_DIR / "figs"
FIG_DIR.mkdir(exist_ok=True)

# 这两张切图只用来"肉眼判断谁是谁"，不入库：单张 7—8 MB，D2 的 w6_channels.png 已含切片效果
# Image.fromarray(cut_rows).save(FIG_DIR / "w6_cut_rows.png")
# Image.fromarray(cut_cols).save(FIG_DIR / "w6_cut_cols.png")

# 3) 三个通道分别是什么
r = arr[:, :, 0]
g = arr[:, :, 1]
b = arr[:, :, 2]
print(r.shape)        # (H, W) —— 注意 3 没了

# 各画一张灰度图，并排 1×3
# 要求：
#   - 三张子图标题写 "R" / "G" / "B"
#   - 用 plt.subplots(1, 3, figsize=(12, 4))
#   - 存到 figs/w6_rgb_split.png

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]   # 中文别变方块
plt.rcParams["axes.unicode_minus"] = False              # 负号别变方块

# 准备画布
fig, ax = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
for i, (name, ch) in enumerate(zip("RGB", (r, g, b))):
    # 画RGB三层
    ax[i].imshow(ch, cmap="gray", vmin=0, vmax=255)     # ← 灰度 + 锁死 0—255
    # 子图标题
    ax[i].set_title(f"{name}  mean={ch.mean():.0f}", fontsize=16)   # 数字陪着图一起看
    ax[i].axis("off")

# 保存图像
fig.savefig(FIG_DIR / "w6_rgb_split.png", dpi=150, bbox_inches="tight")

# 展示图象
plt.show()

"""
- 一张普通照片，R、G、B 三张图亮度差不多还是差很多？为什么？ ———— 亮度差的有点多，原图阴影区域蓝色最暗，绿色其次，红色最亮；不知道原因
- 如果拍一张红色的东西，哪张图最亮？ ———— 应该是红色最亮，蓝色最暗  ———— “R 通道图”不是“红色的图”，是“每个像素有多红”的亮度图。​越红的地方，R 图越白。
- 如果拍的是白色墙，三张图会怎样？ ———— 都很亮
"""

# 4) 打印一小块，看见"数字"
crop = arr[100:106, 100:106, 0]     # 从 (100,100) 取 6×6，只要 R 通道
print(crop)
# 一个 6×6 的整数矩阵，数字在 0—255 之间

# 5) 两个库读同一张图，结果不一样
arr_pil = np.array(Image.open(IMG_PATH).convert("RGB"))
arr_plt = plt.imread(IMG_PATH)

print(arr_pil.dtype, arr_pil.min(), arr_pil.max(), arr_pil.shape)
print(arr_plt.dtype, arr_plt.min(), arr_plt.max(), arr_plt.shape)
#   → 一个是 uint8 / 0—255 / (H,W,3)
#   → 一个是 float32 / 0.0—1.0 / (H,W,3)
#   ⚠️ 如果你读的是 png（比如 figs/ 里那两张图），plt.imread 会给你 (H,W,4)——
#      第 4 个通道是透明度（alpha）。jpg 没有 alpha，所以是 3。这就是为什么统一 convert("RGB")。

"""
- arr[100, 200] 和 arr[200, 100] 是同一个像素吗？（试一下，说出为什么） ———— 绝对不是，前者在第100行，200列，后者在第200行，100列
- 一张 4000×3000 的手机照片，arr.shape 是多少？这个数组占多少 MB？（4000*3000*3 字节，自己除一下） ———— (4000, 3000, 3)；36.0MB
- convert("RGB") 如果去掉，一张手机照片读出来会是什么？为什么一定要转？ ———— 带有4个通道或是只有一个通道的灰度图；预训练的卷积模型一般为3通道
"""

# 5) 同一个数组，只改 dtype
arr_u8  = np.array(Image.open(IMG_PATH).convert("RGB"))   # uint8  0—255
arr_f32 = arr_u8.astype(np.float32)                       # float32 还是 0—255

print(arr_u8.dtype,  arr_u8.min(),  arr_u8.max())     # uint8   0 255
print(arr_f32.dtype, arr_f32.min(), arr_f32.max())    # float32 0.0 255.0

fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
ax[0].imshow(arr_u8);  ax[0].set_title("uint8 · 0—255 → 正常", fontsize=14)
ax[1].imshow(arr_f32); ax[1].set_title("float32 · 0—255 → 裁成白", fontsize=14)
for a in ax:
    a.axis("off")
fig.savefig(FIG_DIR / "w6_255w.png", dpi=150, bbox_inches="tight")