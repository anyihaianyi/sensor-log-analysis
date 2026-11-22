import os, torch, time
import numpy as np
import torch.nn.functional as F
from PIL import Image
from pathlib import Path

# 拿 D3 的 5×5 矩阵 A 和 k_ones
# 手写版结果你已经有：[[36,42,36],[42,49,42],[36,42,36]]
# 框架版：F.conv2d 要求 4 维输入 (N, C, H, W)
#   把 A 变成 (1, 1, 5, 5)，k_ones 变成 (1, 1, 3, 3)
#   out = F.conv2d(A4, K4)
#   打印 out.shape 和 out
# 回答：和你的结果一样吗？差多少？（用 np.allclose 检查）
A = torch.tensor([[1,2,3,2,1],
              [2,4,6,4,2],
              [3,6,9,6,3],
              [2,4,6,4,2],
              [1,2,3,2,1]], dtype=torch.float32)
k_ones = torch.ones((3,3), dtype=torch.float32)
A4 = A.view(1, 1, 5, 5)
K4 = k_ones.view(1, 1, 3, 3)
out = F.conv2d(A4, K4)
print(out.shape, out)

out2 = [[36,42,36],[42,49,42],[36,42,36]]
print(np.allclose(out, out2)) # True

# 用 480×270 或 640×360 的真图（3 通道），同一个 Sobel-x 核
# 分三次计时：
# (a) 你的 conv2d_naive
# (b) F.conv2d 在 CPU
# (c) F.conv2d 在 GPU（记得 .cuda() 和 torch.cuda.synchronize()）
#
# ⚠️ 计时必须注意：
#   - GPU 是异步的，不同步就计时，会量出"0 毫秒"这种假数
#   - 单次计时误差大，跑 10 次取平均
#   - 第一次调用有预热开销，先跑 2 次丢掉
#
# 打印成这样：
#   手写    : xxx ms
#   torch CPU: xxx ms
#   torch GPU: xxx ms
#   CPU 比手写快 xx 倍 / GPU 比手写快 xx 倍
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

BASE_DIR = Path(__file__).resolve().parents[2]
IMG_PATH = os.path.join(BASE_DIR, "data", "samples", "my_photo.jpg")

img = Image.open(IMG_PATH).convert("RGB").resize((480, 270))
img_numpy = np.array(img)
img_tensor = torch.from_numpy(img_numpy).unsqueeze(0)
img_tensor = img_tensor.permute(0, 3, 1, 2).float() # 手动改位置

kernels = {"identity":[[0,0,0],[0,1,0],[0,0,0]],
           "blur":np.array([[1,1,1],[1,1,1],[1,1,1]])/9,
           "sobel_x":[[-1,0,1],[-2,0,2],[-1,0,1]], 
           "sobel_y":[[-1,-2,-1],[0,0,0],[1,2,1]],
           "sharpen":[[0,-1,0],[-1,5,-1],[0,-1,0]], 
           "emboss":[[-2,-1,0],[-1,1,1],[0,1,2]]
          }
sobel_x = torch.tensor(kernels["sobel_x"], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
device = "cuda"

def bench(fn, n=10, warmup=2, tag=""):
    for _ in range(warmup):          # 预热，丢掉
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) / n * 1000      # ← 秒转毫秒，在这里一次性做对
    print(f"{tag:10s}: {ms:8.3f} ms")
    return ms

# ⚠️ 关键的三个等号
img_cpu = img_tensor                                   # (1, 3, 270, 480)
k_cpu   = sobel_x.repeat(3, 1, 1, 1)                   # (3, 1, 3, 3)
img_gpu = img_tensor.to(device)                        # ← 接住！
k_gpu   = k_cpu.to(device)                             # ← 接住！

t1 = bench(lambda: conv2d_naive(img, kernels["sobel_x"]), n=3, tag="手写")
t2 = bench(lambda: F.conv2d(img_cpu, k_cpu, groups=3),    n=10, tag="torch CPU")
t3 = bench(lambda: F.conv2d(img_gpu, k_gpu, groups=3),    n=10, tag="torch GPU")
print(f"CPU 比手写快 {round(t1/t2, 2)} 倍 / GPU 比手写快 {round(t1/t3, 2)} 倍")

"""
1. 手写是 1 秒，其实"也不是不能用"。那为什么没人手写？（自己算：YOLO26n 一张图约几十层卷积，平均几十个通道，粗算要多久） ———— 几千秒吧
2. 为什么 GPU 能快 18000 倍，而 CPU 只能快 400 倍？（提示：CPU 有 24 个线程，GPU 有几千个核心；卷积的每个输出像素是独立算的，天然能并行） ———— GPU可以并行运算
3. W5 那次"200 个点 GPU 更慢"，和今天"GPU 快 18000 倍"，矛盾吗？（这个问题是这周最重要的一个，答案在下面） ———— 不矛盾，cpu要先传参给gpu才能运算，那次传参需要的时间大于运算的时间了
"""

# 输入：1 张 3 通道的图 → (1, 3, H, W)
#
# 情况 A：1 个 3×3 核
#   权重形状必须是 (1, 3, 3, 3) = (C_out, C_in, kh, kw)
#   输出 → (1, 1, H-2, W-2)
#   回答：3 个通道去哪了？（分别卷，然后相加 → 变成 1 个数） ———— 跨通道加权求和了，就只返回了一个通道
#
# 情况 B：32 个 3×3 核
#   权重形状 (32, 3, 3, 3)
#   输出 → (1, 32, H-2, W-2)
#   回答：32 个特征图，每个是"一种看法" ———— 每一个核都提取了一种特征，最后32张特征图叠在一起输出，这 32 张特征图，绝对不会“融合/叠加”成 1 张图！它们是“平行堆叠”在一起，变成了一本 32 页的“厚册子”（32 个通道）直接输出的！
#
# 情况 C：如果你就是要"逐通道独立处理"（像 D3 那样）
#   用 groups=3，权重形状 (3, 1, 3, 3)      # “权重形状”就是“卷积核的 4 维尺寸大小”
#   输出 → (1, 3, H-2, W-2)
#   ⚠️ 不加 groups 会直接报错，把报错原文抄进注释
#
# 数一下参数量：情况 B 有几个参数？(32*3*3*3 = ?) ———— 864

out_naive = conv2d_naive(img, kernels["sobel_x"])     # (268, 478, 3)
out_fw    = F.conv2d(img_cpu, k_cpu, groups=3)        # (1, 3, 268, 478)

print(np.allclose(out_naive.transpose(2, 0, 1), out_fw[0].numpy(), atol=1e-3)) # True