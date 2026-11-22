import os, torch, time
import numpy as np
import torch.nn.functional as F
from PIL import Image
from pathlib import Path
import torch.nn as nn
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]   # 中文别变方块
plt.rcParams["axes.unicode_minus"] = False              # 负号别变方块
# 用你的手写卷积 + 一个 2×2 的池化
# 池化的做法极简单：把图切成 2×2 的小块，每块取最大值（max pooling）
#
# 1) 用 numpy 实现 maxpool2x2（纯切片，不用框架）
#    H, W = img.shape
#    img[:H//2*2, :W//2*2].reshape(H//2, 2, W//2, 2).max(axis=(1, 3))
#    ⭐ 这一行是 numpy 的进阶技巧，看懂它比背下来重要：
#       先 reshape 成 (h/2, 2, w/2, 2)，再在后两维上取 max
img = np.array([[36, 42, 36], [42, 49, 42], [36, 42, 36]])
H, W = img.shape
out = img[:H//2*2, :W//2*2].reshape(H//2, 2, W//2, 2).max(axis=(1, 3))
print(out)

# 2) 对 D4 的 sobel_x 特征图做一次池化，看 shape 变化
#    回答：shape 从 (270, 480) 变成什么？如果某一维是奇数（比如 271），那行切片代码会丢掉什么？ ———— 丢掉那一维的最后一组数据确保那一维是偶数
kernels = {"identity":[[0,0,0],[0,1,0],[0,0,0]],
           "blur":np.array([[1,1,1],[1,1,1],[1,1,1]])/9,
           "sobel_x":[[-1,0,1],[-2,0,2],[-1,0,1]], 
           "sobel_y":[[-1,-2,-1],[0,0,0],[1,2,1]],
           "sharpen":[[0,-1,0],[-1,5,-1],[0,-1,0]], 
           "emboss":[[-2,-1,0],[-1,1,1],[0,1,2]]
          }
BASE_DIR = Path(__file__).resolve().parents[2]
IMG_PATH = os.path.join(BASE_DIR, "data", "samples", "my_photo.jpg")
img = Image.open(IMG_PATH).convert("RGB").resize((480, 270))
FIG_DIR = BASE_DIR / "figs"
img_numpy = np.array(img)
img_tensor = torch.from_numpy(img_numpy).unsqueeze(0)
img_tensor = img_tensor.permute(0, 3, 1, 2).float()
sobel_x = torch.tensor(kernels["sobel_x"], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)
out = F.conv2d(img_tensor, sobel_x)
max_pool = nn.MaxPool2d(kernel_size=2, stride=2)
out_max = max_pool(out)
print(out.shape, out_max.shape)

# 3) 连续池化 3 次，形状怎么变？
#    存 figs/w6_pooling.png：原图 / 池化1次 / 池化2次 / 池化3次 四张并排
def to_img(t):
    """(1,1,H,W) torch 张量 → (H,W) 归一化后的 numpy"""
    a = t[0, 0].detach().cpu().numpy()          # 4维 → 2维
    return (a - a.min()) / (a.max() - a.min() + 1e-8)

base = F.conv2d(img_tensor, sobel_x)     # (1,1,268,478)
p1, p2, p3 = max_pool(base), max_pool(max_pool(base)), max_pool(max_pool(max_pool(base)))

fig, ax = plt.subplots(1, 4, figsize=(20, 4))
for a, t, name in zip(ax, [base, p1, p2, p3], ["Sobel 原图", "池化1次", "池化2次", "池化3次"]):
    im = to_img(t)
    a.imshow(im, cmap="gray")
    a.axis("off")
    a.set_title(f"{name}\n{im.shape[0]}×{im.shape[1]}", fontsize=14)
fig.tight_layout()
fig.savefig(FIG_DIR / "w6_pooling.png", dpi=150, bbox_inches="tight")