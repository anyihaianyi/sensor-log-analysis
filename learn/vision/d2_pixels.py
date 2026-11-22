import os
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]   # 中文别变方块
plt.rcParams["axes.unicode_minus"] = False              # 负号别变方块

BASE_DIR = Path(__file__).resolve().parents[2]
IMG_PATH = os.path.join(BASE_DIR, "data", "samples", "my_photo.jpg")
FIG_DIR = BASE_DIR / "figs"

# 路径同 D1
arr = np.array(Image.open(IMG_PATH).convert("RGB"))

# 准备画布
fig, ax = plt.subplots(2, 3, figsize=(15, 8))

# ── 1) 裁剪：纯切片
#    取中间一块：H, W = arr.shape[:2]
#    crop = arr[H//4 : H*3//4, W//4 : W*3//4]
#    打印 crop.shape，并画进最后那张 2×3 大图里
#    回答：为什么切完 .shape 的第三维还是 3？  ———— 没有动通道那一维，当然是3
H, W = arr.shape[:2]
crop = arr[H//4 : H*3//4, W//4 : W*3//4]
print(crop.shape)

ax[1, 0].imshow(crop)
ax[1, 0].set_title("纯切片", fontsize="20")
ax[1, 0].axis("off")

# ── 2) 翻转：还是切片
#    arr[:, ::-1]      ← 左右镜像（想想为什么是第二个位置）
#    arr[::-1, :]      ← 上下颠倒
#    arr[::-1, ::-1]   ← 同时
#    三张并排画，一行三列
#    回答：::-1 在 numpy 里做了什么？（回到 W4 D2 讲过的 view，它真的"翻转"了吗，还是只是"倒着读"？） ———— 只是在内存里倒着读，没有再占一个内存
for i, ch in enumerate((arr[:, ::-1], arr[::-1, :], arr[::-1, ::-1])):
    ax[0, i].imshow(ch, vmin=0, vmax=255)
    ax[0, i].axis("off")
ax[0, 0].set_title("左右镜像", fontsize="20")
ax[0, 1].set_title("上下颠倒", fontsize="20")
ax[0, 2].set_title("上下左右翻转", fontsize="20")

# ── 3) 转灰度：手写公式，然后和 PIL 对答案（今天最重要的一题）
#    gray = 0.299*R + 0.587*G + 0.114*B
#    注意：算完是 float，要 .astype(np.uint8) 才能存图
#    和 np.array(Image.open(IMG_PATH).convert("L")) 逐像素比
#    算一下最大差值：np.abs(gray - gray_pil).max()
#    回答：差多少？为什么不是 0（提示：PIL 用了整数近似）
#    ✅ 我实测过这条：加权公式和 PIL 的最大差是 0.5（就是四舍五入的误差），
#       如果你算出 0.4—0.6，说明你写对了。差几十就是公式写错了。
#    再试：直接用 (R+G+B)/3 会怎样？画出来和加权版对比，说出区别
#    ✅ 这条我也实测了：(R+G+B)/3 和 PIL 的最大差是 56。为什么差这么多？
#       （提示：人眼对绿色的敏感度是蓝色的 5 倍多，0.587 vs 0.114）
R, G, B = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
gray_f = 0.299*R + 0.587*G + 0.114*B          # float64，别急着 astype
gray_pil = np.array(Image.open(IMG_PATH).convert("L"))
print("最大差 =", np.abs(gray_f - gray_pil).max())      # → 0.5 左右

gray = gray_f.astype(np.uint8)                 # ← 要存图/画图时，最后才转

avg = arr.astype(np.float32).mean(axis=2)          # 一行，先转 float 再平均
print("最大差 =", np.abs(avg - gray_pil).max())     # → 22.3

# ── 4) 亮度：小心 uint8 溢出（必须撞）
#    bright = arr + 50                ← 直接加，看结果
#    print(arr[0,0], bright[0,0])     ← 找一个接近 255 的像素看
#    回答：250 + 50 变成了什么？为什么？ ———— 54
#    正确写法：np.clip(arr.astype(np.int16) + 50, 0, 255).astype(np.uint8)
#    （加 50 那张画进最后的大图；不用单独存）
bright = arr + 50
print(arr[1150, 50], bright[1150, 50]) # [234 167  89] [ 28 217 139]，234+50=284，284−256=28
bright = np.clip(arr.astype(np.int16) + 50, 0, 255).astype(np.uint8) # clip()可以掐头去尾，小于0记为0，大于255记为255
ax[1, 1].set_title("提亮50", fontsize="20")
ax[1, 1].imshow(bright, vmin=0, vmax=255)
ax[1, 1].axis("off")

# ── 5) 二值化：图像 → 只有两个值
#    gray = 手写灰度（复用第 3 题）
#    binary = (gray > 128) * 255      ← 布尔 * 255，得到 0 或 255
#    打印 binary.dtype 和 np.unique(binary)
#    回答：这一步丢了什么信息？为什么很多算法还是喜欢它？ ———— 丢了细节和层次感，但是抗干扰
binary = (gray > 128) * 255
print(binary.dtype, np.unique(binary)) # int64 [  0 255]

# ── 6) 通道替换：把红蓝对调
#    swapped = arr[:, :, ::-1]        ← 为什么这个能一次换掉 R 和 B？ ———— 三通道的默认顺序是RGB，-1调换顺序变为BGR
#    画出来
#    回答：这和 arr[:, :, [2,1,0]] 是一回事吗？ ———— 由于取出来的arr是三通道，所以是一样的
swapped = arr[:, :, ::-1]
ax[1, 2].imshow(swapped)
ax[1, 2].set_title("红蓝对调", fontsize='20')
ax[1, 2].axis("off")

# 保存图像
fig.savefig(FIG_DIR / "w6_channels.png", dpi=150, bbox_inches="tight")

# 展示图象
plt.show()