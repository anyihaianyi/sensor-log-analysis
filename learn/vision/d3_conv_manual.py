import os
import numpy as np
from PIL import Image
from pathlib import Path
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]   # 中文别变方块
plt.rcParams["axes.unicode_minus"] = False              # 负号别变方块

def conv2d_naive(img, kernel):
    """
    img    : (H, W) 或 (H, W, C) 的二维/三维数组
    kernel : (kh, kw) 的二维数组
    返回    : (H-kh+1, W-kw+1) 或 (H-kh+1, W-kw+1, C)
    """
    # 你要自己写的部分。提示：
    #   1. 先算输出尺寸：out_h = H - kh + 1，out_w = W - kw + 1
    #   2. 造一个全 0 的输出数组（注意 dtype 用 float32，别用 uint8）
    #   3. 双层 for 循环遍历输出的每一个位置 (y, x)
    #   4. 在 (y, x) 处：从 img 里切出 img[y:y+kh, x:x+kw]
    #      和 kernel 相乘（注意三维时 kernel 要广播到 (kh,kw,1)）
    #   5. 乘完求和（三维时按前两维求和，通道保留）
    #   6. 赋值给 out[y, x]
    img = np.array(img, dtype="float32")
    kernel = np.array(kernel, dtype="float32")

    kh, kw = kernel.shape

    if img.ndim == 2:
        H, W = img.shape

        out_h = H - kh + 1
        out_w = W - kw + 1

        output = np.zeros((out_h, out_w), dtype="float32")

        for i in range(out_h):
            for j in range(out_w):
                patch = img[i:i+kh, j:j+kw]
                output[i, j] = np.sum(patch * kernel)
        return output

    elif img.ndim == 3:
        H, W, C = img.shape

        out_h = H - kh + 1
        out_w = W - kw + 1

        output = np.zeros((out_h, out_w, C), dtype="float32")
        for c in range(C):
            for i in range(out_h):
                for j in range(out_w):
                    patch = img[i:i+kh, j:j+kw, c]
                    output[i, j, c] = np.sum(patch * kernel)
        return output

# 自测 A：用第一步那个 5×5 矩阵 + 全 1 核，看是不是 36/42/49
A = np.array([[1,2,3,2,1],
              [2,4,6,4,2],
              [3,6,9,6,3],
              [2,4,6,4,2],
              [1,2,3,2,1]], dtype=np.float32)
k_ones = np.ones((3,3), dtype=np.float32)
print(conv2d_naive(A, k_ones))
#   → 必须是 [[36,42,36],[42,49,42],[36,42,36]]

# 自测 B：恒等核（只有中心是 1）
k_eye = np.array([[0,0,0],[0,1,0],[0,0,0]], dtype=np.float32)
print(conv2d_naive(A, k_eye).shape)
#   → 必须是 A 的"中心 3×3"：[[4,6,4],[6,9,6],[4,6,4]]
#     ⭐ 这一条最关键：恒等核能把原图"原样取出来"，
#        说明你的"窗口位置"和"输出位置"对得上。
#        如果这里对不上，后面所有图都会错位，而且错得很像"有 bug 但不明显"。

# 自测 C：形状
print(conv2d_naive(np.zeros((10, 12)), k_ones).shape)     # → (8, 10)
print(conv2d_naive(np.zeros((10, 12, 3)), k_ones).shape)  # → (8, 10, 3)

# 拿 D1 的 my_photo.jpg，先缩小（不然慢）
#   用 Image.open(...).convert("RGB").resize((480, 270))
#   ⚠️ 注意：PIL 的 resize 参数是 (宽, 高)，得到的是 shape = (270, 480, 3)。
#      这里"先宽后高"，和 numpy 的"先高后宽"是反的——又是一个反着的地方。
#      存盘前 print 一下 shape 确认，别猜。
#   
# 用 k_eye 卷一次 → 应该和原图的中心区域一模一样（肉眼看不出差别）
#    这一步做完，把两张图并排，说明"我的卷积是对的"
#
# 再用 Sobel-x 卷一次：ker = [[-1,0,1],[-2,0,2],[-1,0,1]]
#    这个核的答案：输出会有正有负
#    先 print(out.min(), out.max()) 看范围
#    然后想：怎么把它显示成图？（负数的像素在屏幕上是什么？）
#    → 提示：np.abs() 取绝对值；或用 (out - out.min()) / (out.max() - out.min())
#    存 figs/w6_sobel_raw.png
BASE_DIR = Path(__file__).resolve().parents[2]
IMG_PATH = os.path.join(BASE_DIR, "data", "samples", "my_photo.jpg")
FIG_DIR = BASE_DIR / "figs"

img = Image.open(IMG_PATH).convert("RGB").resize((480, 270))
arr = np.array(img)
print(arr.shape)

fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
out = conv2d_naive(arr, k_eye)
ax[0].imshow(out.astype(np.uint8))
ax[1].imshow(arr)
ax[0].axis("off")
ax[1].axis("off")
fig.savefig(FIG_DIR / "w6_contrast.png", dpi=150, bbox_inches="tight")
plt.show()

ker = [[-1,0,1],[-2,0,2],[-1,0,1]]
out = conv2d_naive(arr, ker)
print(out.min(), out.max()) # -874.0 693.0
out_norm = (out - out.min()) / (out.max() - out.min() + 1e-8)
fig, ax = plt.subplots(1, 1, figsize=(6, 4), sharey=True)
ax.imshow(out_norm)
ax.axis("off")
fig.savefig(FIG_DIR / "w6_sobel_raw.png", dpi=150, bbox_inches="tight")
plt.show()
