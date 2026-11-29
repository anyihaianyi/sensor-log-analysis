import time, torch, numpy as np
import matplotlib.pyplot as plt 
from pathlib import Path
from ultralytics import YOLO
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]   # 中文别变方块
plt.rcParams["axes.unicode_minus"] = False              # 负号别变方块

ROOT = Path(__file__).resolve().parents[3]
PATH = ROOT / "data/samples/my_photo.jpg"
CONF, IOU = 0.25, 0.5

model = YOLO(ROOT / "weights/yolo11n.pt")

conf = [0.01, 0.05, 0.1, 0.25, 0.5, 0.7]
k = []
for c in conf:
    r = model(PATH, conf=c, verbose=False)[0]
    names = [model.names[int(k)] for k in r.boxes.cls]
    print(f"conf={c:<5} → {len(r.boxes):2d} 个框  {names}")
    k.append(len(r.boxes))

fig, ax = plt.subplots(figsize=(9, 4), dpi=80)
ax.plot(conf, k, "o-", linewidth=2, markersize=7)
ax.set_xlabel("conf 阈值"); ax.set_ylabel("检测框数量")
ax.set_title("置信度阈值 vs 框数量（YOLO11n / 我的照片）")
ax.grid(alpha=0.3)
ax.annotate("默认 0.25\n只剩 1 个框", xy=(0.25, 1), xytext=(0.32, 5),
            arrowprops=dict(arrowstyle="->", color="red"), color="red")
fig.savefig(ROOT / "figs/w7_conf_sweep.png", dpi=150, bbox_inches="tight")
plt.close(fig)




def bench(source, dev, n=20):
    for _ in range(3):                                  # ← 为什么要先跑 3 次？ ———— GPU预热
        model(source, device=dev, verbose=False)
    if dev == 0: torch.cuda.synchronize()
    totals, parts = [], {"preprocess": [], "inference": [], "postprocess": []}
    for _ in range(n):
        t0 = time.perf_counter()
        r = model(source, device=dev, verbose=False)[0]
        if dev == 0: torch.cuda.synchronize()           # ← 这行不加会怎样？ ———— time.perf_counter() 测到的只是 CPU 把任务提交给 GPU 的时间（微秒级），而不是 GPU 真正算完的时间。
        totals.append((time.perf_counter() - t0) * 1000)
        for k in parts: parts[k].append(r.speed[k])
    out = {k: round(float(np.median(v)), 1) for k, v in parts.items()}
    out["total"] = round(float(np.median(totals)), 1)
    return out

big = PATH
small = np.array(Image.open(PATH).convert("RGB").resize((640, 480)))[:, :, ::-1].copy()

# ---- bench 柱状图 ----
res = {"原图 CPU": bench(big, "cpu"), "原图 GPU": bench(big, 0),
       "640 CPU": bench(small, "cpu"), "640 GPU": bench(small, 0)}
xs = np.arange(len(res))
fig, ax = plt.subplots(figsize=(9, 4.5), dpi=80)
ax.bar(xs - 0.2, [v["total"] for v in res.values()], 0.4, label="端到端")
ax.bar(xs + 0.2, [v["inference"] for v in res.values()], 0.4, label="其中：推理")
ax.set_xticks(xs); ax.set_xticklabels(res.keys())
ax.set_ylabel("毫秒"); ax.set_title("端到端耗时 vs 纯推理耗时（单张图，中位 20 次）")
ax.legend(); ax.grid(axis="y", alpha=0.3)
fig.savefig(ROOT / "figs/w7_bench.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print("原图 4096x3072  CPU :", bench(big, "cpu"))
print("原图 4096x3072  GPU :", bench(big, 0))
print("已缩到 640x480 CPU :", bench(small, "cpu"))
print("已缩到 640x480 GPU :", bench(small, 0))