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
img = Image.open(IMG_PATH).convert("RGB").resize((480, 270))
arr = np.array(img)

def conv2d_naive(img, kernel):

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

"""
核	                               你猜的效果	                  它真正的作用
[[0,0,0],[0,1,0],[0,0,0]]	       放大作用	                   原样输出（恒等）——对照组
[[1,1,1],[1,1,1],[1,1,1]]/9	       降低清晰度	               模糊（邻域平均）
[[-1,0,1],[-2,0,2],[-1,0,1]]	   找垂直的线条	               竖直边缘（Sobel-x）
[[-1,-2,-1],[0,0,0],[1,2,1]]	   找水平的线条	               水平边缘（Sobel-y）
[[0,-1,0],[-1,5,-1],[0,-1,0]]	   模糊四个角落，越中间越突出   锐化（原图 + 边缘）
[[-2,-1,0],[-1,1,1],[0,1,2]]	   左上角较暗，右下角较亮	    浮雕（一侧亮一侧暗）
"""

# 1) 一次循环，把 6 个核都卷一遍
#    kernels = {"identity": ..., "blur": ..., "sobel_x": ..., ...}
#    对每一个：(a) 用 conv2d_naive 卷 (b) 归一化到 0—255 (c) 收集起来
kernels = {"identity":[[0,0,0],[0,1,0],[0,0,0]],
           "blur":np.array([[1,1,1],[1,1,1],[1,1,1]])/9,
           "sobel_x":[[-1,0,1],[-2,0,2],[-1,0,1]], 
           "sobel_y":[[-1,-2,-1],[0,0,0],[1,2,1]],
           "sharpen":[[0,-1,0],[-1,5,-1],[0,-1,0]], 
           "emboss":[[-2,-1,0],[-1,1,1],[0,1,2]]
          }
output = []
for value in kernels.values():
    out = conv2d_naive(arr, value)
    out_norm = (out - out.min()) / (out.max() - out.min() + 1e-8)
    output.append(out_norm)

# 2) 画成 2×3 的网格（这是交付物，要认真排版）
#    - 每张子图标题写核的名字
#    - 关掉坐标轴（ax.axis("off")）—— 有刻度线的图看起来像截图，不像成品
#    - fig.suptitle 写一句总的
#    - dpi=150，不然存出来的图糊
#    - plt.tight_layout() 再 savefig
fig, ax = plt.subplots(2, 3, figsize=(15, 8), sharey=True)
num = 0
for i in range(2):
    for j in range(3):
        ax[i, j].imshow(output[num])
        ax[i, j].axis("off")
        num += 1
ax[0, 0].set_title("identity", fontsize="20")
ax[0, 1].set_title("blur", fontsize="20")
ax[0, 2].set_title("sobel_x", fontsize="20")
ax[1, 0].set_title("sobel_y", fontsize="20")
ax[1, 1].set_title("sharpen", fontsize="20")
ax[1, 2].set_title("emboss", fontsize="20")
fig.suptitle("同一张照片 × 六种 3×3 卷积核")
plt.tight_layout()
fig.savefig(FIG_DIR / "w6_kernel_grid.png", dpi=150, bbox_inches="tight")
plt.show()

# 3) ⚠️ 归一化这一步，是今天的技术难点
#    卷积输出范围：有的 0—255（恒等/模糊），有的 -1000—+1000（边缘）
#    如果都直接 imshow，边缘那几张会全黑或全白
#    所以每个输出都做一次：
#        out_norm = (out - out.min()) / (out.max() - out.min() + 1e-8)
#    然后问自己：这样归一化，会不会"骗人"？（边缘图看起来很亮，是不是因为被拉满了？） #  图与图之间不再可比，sobel_x 的 0.5 和 blur 的 0.5 完全是两回事。归一化之后不能再做算术
#    ⚠️ 注意 identity 那一张：原图本来就接近铺满 0—255，归一化后变化不大，
#       但如果你的照片偏暗（比如 min=20 max=180），归一化后会明显变亮、对比变强。
#       所以"identity ≈ 原图"只在你的照片本身对比度够高时成立。这一点自己观察一下。

"""
- 2 号是模糊，5 号是锐化。那"锐化"能不能用"原图减去模糊"做出来？（试一下：img - blur(img)*0.5）
- sobel_x 输出有正有负。正和负分别代表什么？（提示：想一想"左边比右边亮"和"右边比左边亮"） ———— sobel_x 的本质是 “右边的像素减去左边的像素”，如果结果是正数：说明右边比左边亮。也就是光线从暗走向亮，如果结果是负数：说明右边比左边暗。也就是光线从亮走向暗
- 如果一个核全 0 会怎样？这个"没用"的核告诉你什么事？ ———— 输出的图像将是一张“纯黑”的图（所有像素值都是 0）。
"""

fig, ax = plt.subplots(1, 1, figsize=(6, 3), sharey=True)
raw_id    = conv2d_naive(arr, kernels["identity"])   # float32, 0—255
raw_blur  = conv2d_naive(arr, kernels["blur"])
sharp_raw = raw_id - raw_blur * 0.5                  # ← 先用原始值算
sharp     = (sharp_raw - sharp_raw.min()) / (sharp_raw.max() - sharp_raw.min() + 1e-8)   # 最后才归一化
ax.imshow(sharp)
ax.axis("off")
fig.savefig(FIG_DIR / "w6_sharpen.png", dpi=150, bbox_inches="tight")
plt.show()